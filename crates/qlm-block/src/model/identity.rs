//! **The identity of a changed model** (engine requirement 21). A model as its checkpoint gives it
//! has the checkpoint's id. One with a replaced part has its own:
//!
//! ```text
//! id = hash of the revision's name, then of each changed part's name and hash
//! ```
//!
//! over the parts that differ, bit for bit, from the saved ones. So a change that changes nothing
//! keeps the id, undoing a change restores it, and the order of the changes does not matter. A
//! part's hash takes in its settings and the name, shape and bits of each of its arrays. The hashes are
//! [`qlm_program::template::ContentHasher`]'s, under the names below.
//!
//! The parts are those a model can be given anew: the value table, attention, relevance and the
//! readout. How a table is stored (sparse or dense) is no part.

use super::Model;
use crate::address::Relevance;
use crate::embed::Embeddings;
use qlm_program::template::ContentHasher;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// The saved model that one was made from and what was changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Derivation {
    /// The saved model's id.
    pub parent: String,
    /// Per changed part, its hash as saved and now.
    pub change: BTreeMap<&'static str, (String, String)>,
}

impl Derivation {
    /// The changed model's id.
    fn id(&self) -> String {
        let mut h = ContentHasher::new(CHANGED);
        h.text(&self.parent);
        for (part, (_, new)) in &self.change {
            h.text(part);
            h.text(new);
        }
        h.finish().to_string()
    }

    /// `{"parent": id, "change": {part: hash}}`: what the model's id names.
    pub fn to_json(&self) -> Value {
        let change: BTreeMap<_, _> = self.change.iter().map(|(k, (_, new))| (*k, new)).collect();
        json!({"parent": self.parent, "change": change})
    }
}

/// A part's settings and arrays.
#[derive(Default)]
struct Part<'a> {
    settings: Value,
    arrays: Vec<(String, Vec<usize>, Cow<'a, [f64]>)>,
}

impl<'a> Part<'a> {
    fn add(&mut self, name: &str, shape: &[usize], data: impl Into<Cow<'a, [f64]>>) {
        (self.arrays).push((name.into(), shape.to_vec(), data.into()));
    }

    fn table(&mut self, name: &str, e: &'a Embeddings) {
        self.add(name, &[e.rows(), e.d()], e.table());
    }

    fn relevance(&mut self, name: &str, r: &'a Relevance) {
        self.add(&format!("{name}m"), &[r.m.len()], &r.m);
        self.add(&format!("{name}bb"), &[4], &r.bb[..]);
        if let Some(q) = &r.qb {
            self.add(&format!("{name}qb"), &[q.len()], q);
        }
    }

    fn same(&self, o: &Part) -> bool {
        let bits = |x: &[f64], y: &[f64]| {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        (self.settings == o.settings && self.arrays.len() == o.arrays.len())
            && (self.arrays.iter().zip(&o.arrays))
                .all(|(a, b)| a.0 == b.0 && a.1 == b.1 && bits(&a.2, &b.2))
    }

    fn hash(self) -> String {
        let mut h = ContentHasher::new(PART);
        h.text(&self.settings.to_string());
        h.n(self.arrays.len() as u64);
        for (name, shape, data) in &self.arrays {
            h.text(name);
            h.n(shape.len() as u64);
            shape.iter().for_each(|&n| h.n(n as u64));
            data.iter().for_each(|&x| h.f64(x));
        }
        h.finish().to_string()
    }
}

/// What a part's hash and a changed model's are, with what they take in.
const PART: &str = "qlm.model.part/1: settings, then each array's name, shape and f64 bits";
const CHANGED: &str =
    "qlm.model.changed/1: the saved model's id, then each changed part's name and hash";

type Read = for<'a> fn(&'a Model) -> Part<'a>;

const PARTS: [(&str, Read); 4] = [
    ("values", |m| {
        let mut p = Part::default();
        p.table("values", m.value_table());
        p
    }),
    ("attention", |m| Part {
        settings: m.attention.to_json(),
        ..Default::default()
    }),
    ("relevance", |m| {
        let mut p = Part::default();
        p.relevance("", &m.relevance);
        p
    }),
    ("readout", |m| {
        let mut p = Part::default();
        p.add("w", &[m.readout.din + 1, m.readout.v1], &m.readout.w);
        p
    }),
];

impl Model {
    /// This model, made from `from` by replacing parts, under its own identity (the module's
    /// documentation). Every way to replace a part ends here; a caller that sets a field itself
    /// must call it too.
    pub fn derived_from(mut self, from: &Model) -> Model {
        let mut d = from.derivation.clone().unwrap_or_else(|| Derivation {
            parent: from.id.clone(),
            change: BTreeMap::new(),
        });
        for (name, part) in PARTS {
            let (old, new) = (part(from), part(&self));
            if old.same(&new) {
                continue;
            }
            let new = new.hash();
            let first = match d.change.remove(name) {
                Some((first, _)) => first,
                None => old.hash(),
            };
            if first != new {
                d.change.insert(name, (first, new));
            }
        }
        (self.id, self.derivation) = match d.change.is_empty() {
            true => (d.parent, None),
            false => (d.id(), Some(d)),
        };
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_data::{model, Sizes};

    fn changed(m: &Model, f: impl FnOnce(&mut Model)) -> Model {
        let mut c = m.clone();
        f(&mut c);
        c.derived_from(m)
    }

    #[test]
    fn a_changed_model_has_its_own_id_and_an_unchanged_one_the_saved_ones() {
        let m = model(Sizes::SMALL, false, 3);
        assert_eq!(changed(&m, |_| ()).id, m.id);
        // another way to store the same table
        assert_eq!(
            changed(&m, |c| *c = c.clone().with_sparse_embeddings()).id,
            m.id
        );
        assert_eq!(changed(&m, |c| c.values = Some(c.embed.clone())).id, m.id);
        let w = |c: &mut Model| c.readout.w[5] += 1e-15;
        let bb = |c: &mut Model| c.relevance.bb[1] = 0.25;
        let a = changed(&m, w);
        assert_ne!(a.id, m.id);
        let d = a.derivation.as_ref().unwrap();
        assert_eq!((d.parent.as_str(), d.change.len()), (m.id.as_str(), 1));
        assert_eq!(a.id, d.id());
        assert!(a.id.len() == 64 && d.change.contains_key("readout"));
        // the same change gives the same id, in any order; undone, the saved model's
        assert_eq!(changed(&m, w).id, a.id);
        let (ab, ba) = (changed(&a, bb), changed(&changed(&m, bb), w));
        assert!(ab.id == ba.id && ab.id != a.id);
        assert_eq!(changed(&ab, |c| c.relevance = m.relevance.clone()).id, a.id);
        let back = changed(&a, |c| c.readout = m.readout.clone());
        assert!(back.id == m.id && back.derivation.is_none());
        // -0.0 is not 0.0
        let zero = changed(&m, |c| c.relevance.bb[0] = 0.0);
        assert_ne!(zero.id, changed(&m, |c| c.relevance.bb[0] = -0.0).id);
    }
}
