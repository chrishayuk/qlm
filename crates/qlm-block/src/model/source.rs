//! Where a loader's arrays come from: a borrowed checkpoint (each table a loader keeps is copied,
//! as always) or a checkpoint the loader takes the float arrays of, moving each kept table out
//! instead of copying it, so that a table and its copy never coexist while a model loads
//! (COMPRESSION-001, the load peak).
//!
//! Both read the same values in the same order; only who owns the buffers differs. In the moving form an array
//! read after it was moved is an error, never an empty read, so a loader that reads one twice fails its tests.

use qlm_format::{Array, Checkpoint, Error, IntArray, Result};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;
use std::rc::Rc;

pub(crate) struct Source<'a> {
    ck: &'a Checkpoint,
    /// The moving form: the checkpoint's float arrays, moved out of it when the source was made.
    moved: Option<RefCell<BTreeMap<String, Rc<Array>>>>,
    /// The checkpoint's integer arrays, moved out of it (each is taken whole by the section that keeps it).
    ints: Option<RefCell<BTreeMap<String, IntArray>>>,
    taken: RefCell<BTreeSet<String>>,
    /// Who is reading now (a section or a part of the base model), and every array each reader read or took, in
    /// the order first read: what `crate::introspect` reports, computed from the loaders themselves.
    reader: RefCell<String>,
    reads: RefCell<Vec<(String, String)>>,
    /// Arrays a loader read whose table a later stage replaced before inference: (array, replaced by).
    replaced: RefCell<Vec<(String, String)>>,
}

/// While held, the arrays read are recorded as `reader`'s; the previous reader is restored on drop.
pub(crate) struct Reading<'s, 'a> {
    src: &'s Source<'a>,
    prev: String,
}

impl Drop for Reading<'_, '_> {
    fn drop(&mut self) {
        *self.src.reader.borrow_mut() = std::mem::take(&mut self.prev);
    }
}

/// An array read (not taken): a reference into a borrowed checkpoint, or a shared handle in the
/// moving form.
pub(crate) enum Read<'a> {
    Ref(&'a Array),
    Shared(Rc<Array>),
}

impl Deref for Read<'_> {
    type Target = Array;
    fn deref(&self) -> &Array {
        match self {
            Read::Ref(a) => a,
            Read::Shared(a) => a,
        }
    }
}

fn missing(name: &str) -> Error {
    // the words of Checkpoint::array, so both forms refuse alike
    Error::Format(format!("checkpoint has no array {name:?}"))
}

fn moved_twice(name: &str) -> Error {
    Error::Format(format!(
        "{name} was read after the loader moved it out of the checkpoint (a loader defect)"
    ))
}

impl<'a> Source<'a> {
    pub(crate) fn borrowed(ck: &'a Checkpoint) -> Self {
        Source {
            ck,
            moved: None,
            ints: None,
            taken: RefCell::default(),
            reader: RefCell::new("base".into()),
            reads: RefCell::default(),
            replaced: RefCell::default(),
        }
    }

    /// Takes `ck`'s float and integer arrays; what the loader does not take goes back with [`Source::untaken`].
    pub(crate) fn moving_all(ck: &'a mut Checkpoint) -> Self {
        let ints = std::mem::take(&mut ck.ints);
        let mut s = Source::moving(ck);
        s.ints = Some(RefCell::new(ints));
        s
    }

    /// The float arrays the loader did not take (none in the borrowed form), for the next loader of the same
    /// checkpoint. An array only read is returned whole (its last handle is this source's).
    pub(crate) fn untaken(self) -> BTreeMap<String, Array> {
        match self.moved {
            None => BTreeMap::new(),
            Some(m) => (m.into_inner().into_iter())
                .map(|(k, a)| (k, Rc::try_unwrap(a).unwrap_or_else(|a| (*a).clone())))
                .collect(),
        }
    }

    /// Takes `ck`'s float arrays (it keeps its manifest, vocabulary and integer arrays).
    pub(crate) fn moving(ck: &'a mut Checkpoint) -> Self {
        let arrays = std::mem::take(&mut ck.arrays);
        Source {
            moved: Some(RefCell::new(
                arrays.into_iter().map(|(k, a)| (k, Rc::new(a))).collect(),
            )),
            ints: None,
            ck,
            taken: RefCell::default(),
            reader: RefCell::new("base".into()),
            reads: RefCell::default(),
            replaced: RefCell::default(),
        }
    }

    pub(crate) fn config(&self, key: &str) -> Option<&'a Value> {
        self.ck.config(key)
    }

    pub(crate) fn requires(&self) -> Result<Vec<String>> {
        self.ck.requires()
    }

    pub(crate) fn check_requires(&self, supported: &[&str]) -> Result<()> {
        self.ck.check_requires(supported)
    }

    pub(crate) fn vocab(&self) -> &'a [String] {
        &self.ck.vocab
    }

    pub(crate) fn id(&self) -> &'a str {
        &self.ck.id
    }

    /// An integer array to keep or convert: a copy from a borrowed checkpoint; moved out when the
    /// integer arrays were taken.
    pub(crate) fn take_int(&self, name: &str) -> Result<IntArray> {
        let got = self.take_int_unrecorded(name);
        if got.is_ok() {
            self.record(name);
        }
        got
    }

    fn take_int_unrecorded(&self, name: &str) -> Result<IntArray> {
        match &self.ints {
            None => self.ck.int_array(name).cloned(),
            Some(m) => {
                let a = m.borrow_mut().remove(name);
                match a {
                    Some(a) => {
                        self.taken.borrow_mut().insert(name.to_string());
                        Ok(a)
                    }
                    None if self.taken.borrow().contains(name) => Err(moved_twice(name)),
                    // the words of Checkpoint::int_array
                    None => Err(Error::Format(format!(
                        "checkpoint has no integer array {name:?}"
                    ))),
                }
            }
        }
    }

    /// Records the arrays read from now until the guard drops as `who`'s.
    pub(crate) fn reading(&self, who: impl Into<String>) -> Reading<'_, 'a> {
        let prev = std::mem::replace(&mut *self.reader.borrow_mut(), who.into());
        Reading { src: self, prev }
    }

    fn record(&self, name: &str) {
        let who = self.reader.borrow().clone();
        let mut r = self.reads.borrow_mut();
        if !r.iter().any(|(n, w)| n == name && *w == who) {
            r.push((name.to_string(), who));
        }
    }

    /// Records that array `name`, read at load, is replaced by `by` before inference: it is loaded and
    /// checked, and inference never uses it. Called where the replacement is made.
    pub(crate) fn replaced(&self, name: &str, by: &str) {
        self.replaced
            .borrow_mut()
            .push((name.to_string(), by.to_string()));
    }

    /// Every (array, replaced by) pair recorded by [`Source::replaced`].
    pub(crate) fn replacements(&self) -> Vec<(String, String)> {
        self.replaced.borrow().clone()
    }

    /// Every (array, reader) pair, in the order first read.
    pub(crate) fn reads(&self) -> Vec<(String, String)> {
        self.reads.borrow().clone()
    }

    /// Whether the checkpoint has the float array (moved or not).
    pub(crate) fn contains(&self, name: &str) -> bool {
        match &self.moved {
            None => self.ck.arrays.contains_key(name),
            Some(m) => m.borrow().contains_key(name) || self.taken.borrow().contains(name),
        }
    }

    /// The names of the checkpoint's float arrays (moved or not), in order.
    pub(crate) fn names(&self) -> Vec<String> {
        match &self.moved {
            None => self.ck.arrays.keys().cloned().collect(),
            Some(m) => {
                let mut n: BTreeSet<String> = m.borrow().keys().cloned().collect();
                n.extend(self.taken.borrow().iter().cloned());
                n.into_iter().collect()
            }
        }
    }

    /// An array to look at (its shape, a check), not to keep.
    pub(crate) fn array(&self, name: &str) -> Result<Read<'a>> {
        let got = self.array_unrecorded(name);
        if got.is_ok() {
            self.record(name);
        }
        got
    }

    fn array_unrecorded(&self, name: &str) -> Result<Read<'a>> {
        match &self.moved {
            None => self.ck.array(name).map(Read::Ref),
            Some(m) => match m.borrow().get(name) {
                Some(a) => Ok(Read::Shared(Rc::clone(a))),
                None if self.taken.borrow().contains(name) => Err(moved_twice(name)),
                None => Err(missing(name)),
            },
        }
    }

    /// An array to keep: a copy from a borrowed checkpoint; moved out of a taken one (copied
    /// only while a [`Read`] of it is still held).
    pub(crate) fn take(&self, name: &str) -> Result<Array> {
        let got = self.take_unrecorded(name);
        if got.is_ok() {
            self.record(name);
        }
        got
    }

    fn take_unrecorded(&self, name: &str) -> Result<Array> {
        match &self.moved {
            None => self.ck.array(name).cloned(),
            Some(m) => {
                let a = m.borrow_mut().remove(name);
                match a {
                    Some(a) => {
                        self.taken.borrow_mut().insert(name.to_string());
                        Ok(Rc::try_unwrap(a).unwrap_or_else(|a| (*a).clone()))
                    }
                    None if self.taken.borrow().contains(name) => Err(moved_twice(name)),
                    None => Err(missing(name)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ck() -> Checkpoint {
        let mut arrays = BTreeMap::new();
        arrays.insert("a".to_string(), Array::new(vec![2], vec![1.0, 2.0]));
        arrays.insert("b".to_string(), Array::new(vec![1], vec![3.0]));
        Checkpoint {
            path: "x".into(),
            id: "id".into(),
            manifest: serde_json::json!({}),
            vocab: vec![],
            arrays,
            ints: BTreeMap::new(),
        }
    }

    #[test]
    fn what_a_loader_does_not_take_goes_back_whole() {
        let mut c = ck();
        let s = Source::moving_all(&mut c);
        assert_eq!(s.take("a").unwrap().data, [1.0, 2.0]);
        assert_eq!(s.array("b").unwrap().data, [3.0]);
        let rest = s.untaken();
        assert_eq!(rest.keys().collect::<Vec<_>>(), ["b"]);
        assert_eq!(rest["b"].data, [3.0]);
        c.arrays = rest;
        assert!(c.array("a").is_err());
        assert!(Source::borrowed(&ck()).untaken().is_empty());
    }

    #[test]
    fn both_forms_read_and_take_the_same_values() {
        let c = ck();
        let b = Source::borrowed(&c);
        let mut c2 = ck();
        let m = Source::moving(&mut c2);
        for s in [&b, &m] {
            assert_eq!(s.array("a").unwrap().data, vec![1.0, 2.0]);
            assert_eq!(s.take("a").unwrap(), Array::new(vec![2], vec![1.0, 2.0]));
            assert!(s.contains("a") && s.contains("b") && !s.contains("c"));
            assert_eq!(s.names(), vec!["a".to_string(), "b".to_string()]);
            assert_eq!(
                s.take("c").unwrap_err().to_string(),
                c.array("c").unwrap_err().to_string()
            );
        }
        // the borrowed checkpoint is unchanged; the moving one gave up its float arrays
        assert_eq!(c.arrays.len(), 2);
        assert!(c2.arrays.is_empty());
    }

    #[test]
    fn a_moved_array_cannot_be_read_again() {
        let mut c = ck();
        let m = Source::moving(&mut c);
        m.take("a").unwrap();
        for e in [m.take("a").unwrap_err(), m.array("a").err().unwrap()] {
            assert!(e.to_string().contains("after the loader moved it"), "{e}");
        }
        // a borrowed source copies: it can be taken again
        let c = ck();
        let b = Source::borrowed(&c);
        assert_eq!(b.take("a").unwrap(), b.take("a").unwrap());
    }

    #[test]
    fn integer_arrays_are_taken_alike_and_once_when_moved() {
        let mut c = ck();
        c.ints.insert(
            "n".to_string(),
            IntArray::new(vec![2], qlm_format::IntData::U4(vec![7, 8])),
        );
        let b = c.clone();
        let borrowed = Source::borrowed(&b);
        let mut c2 = c.clone();
        let moving = Source::moving_all(&mut c2);
        for s in [&borrowed, &moving] {
            assert_eq!(s.take_int("n").unwrap(), c.ints["n"]);
            assert_eq!(
                s.take_int("m").unwrap_err().to_string(),
                c.int_array("m").unwrap_err().to_string()
            );
            // the float arrays are read alike in both
            assert_eq!(s.array("a").unwrap().data, vec![1.0, 2.0]);
        }
        assert!(moving
            .take_int("n")
            .unwrap_err()
            .to_string()
            .contains("after the loader moved it"));
        assert_eq!(borrowed.take_int("n").unwrap(), c.ints["n"]);
        // the float arrays only read go back whole; the integer arrays do not
        let rest = moving.untaken();
        assert_eq!(rest, c.arrays);
        assert!(c2.ints.is_empty() && c2.arrays.is_empty());
    }

    #[test]
    fn reads_are_recorded_under_their_reader_in_order() {
        let c = ck();
        let s = Source::borrowed(&c);
        s.array("b").unwrap();
        {
            let _r = s.reading("one");
            s.take("a").unwrap();
            s.array("b").unwrap();
            assert!(s.array("zz").is_err());
            {
                let _r = s.reading("two");
                s.take("a").unwrap();
            }
            s.take("a").unwrap();
        }
        s.array("b").unwrap();
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(
            s.reads(),
            vec![
                pair("b", "base"),
                pair("a", "one"),
                pair("b", "one"),
                pair("a", "two")
            ]
        );
    }

    #[test]
    fn a_take_while_read_copies_and_the_read_stays_valid() {
        let mut c = ck();
        let m = Source::moving(&mut c);
        let r = m.array("b").unwrap();
        let t = m.take("b").unwrap();
        assert_eq!(r.data, t.data);
    }
}
