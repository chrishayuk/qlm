//! Projection of Token evidence into words held by one source. A second
//! occurrence in the same source is another witness. A different source
//! makes the outcome ambiguous regardless of the two scores.
use qlm_wgraph::basics::NodeId;
use std::collections::BTreeMap;

/// Why an addressed occurrence can or cannot contribute at this projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// The caller inspected a known row outside the offered population.
    Unoffered,
    Unique,
    Shared,
    UnknownRow,
    OutsideVocabulary,
    NoForm,
}

/// A source is a typed handle supplied by the producer. This can be a
/// position in an ordered set of candidates or a live graph node.
pub(crate) struct Members<S, T> {
    unknown: Option<u32>,
    words: BTreeMap<u32, Option<(S, T)>>,
}

impl<S: Copy + Eq, T> Members<S, T> {
    pub(crate) fn new(unknown: Option<u32>) -> Self {
        Self {
            unknown,
            words: BTreeMap::new(),
        }
    }

    /// Keep one payload per eligible word. Any evidence needed before
    /// projection is observed by the caller on the original graph links.
    pub(crate) fn offer(
        &mut self,
        word: u32,
        source: S,
        first: impl FnOnce() -> T,
        repeat: impl FnOnce(&mut T),
    ) {
        use std::collections::btree_map::Entry;
        if Some(word) == self.unknown {
            return;
        }
        match self.words.entry(word) {
            Entry::Vacant(e) => {
                e.insert(Some((source, first())));
            }
            Entry::Occupied(mut e) => {
                if let Some((owner, payload)) = e.get_mut() {
                    if *owner == source {
                        repeat(payload)
                    } else {
                        *e.get_mut() = None
                    }
                }
            }
        }
    }
    pub(crate) fn eligible(self) -> impl Iterator<Item = (u32, S, T)> {
        self.words
            .into_iter()
            .filter_map(|(word, entry)| entry.map(|(s, p)| (word, s, p)))
    }
    pub(crate) fn admission(&self, form: Option<NodeId>, word: Option<u32>) -> Admission {
        match word {
            None if form.is_none() => Admission::NoForm,
            None => Admission::OutsideVocabulary,
            Some(w) if Some(w) == self.unknown => Admission::UnknownRow,
            Some(w) => match self.words.get(&w) {
                None => Admission::Unoffered,
                Some(None) => Admission::Shared,
                Some(Some(_)) => Admission::Unique,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_support_is_one_word_and_adding_a_rival_is_order_independent() {
        for sources in [[1, 2, 1], [2, 1, 1], [1, 1, 2]] {
            let mut m = Members::new(Some(3));
            for source in sources {
                m.offer(0, source, || 1, |n| *n += 1);
            }
            m.offer(3, 0, || 1, |_| unreachable!());
            m.offer(2, 1, || 1, |_| unreachable!());
            m.offer(2, 1, || unreachable!(), |n| *n += 1);
            assert_eq!(m.admission(Some(9), Some(7)), Admission::Unoffered);
            assert_eq!(m.admission(None, None), Admission::NoForm);
            assert_eq!(m.admission(Some(9), None), Admission::OutsideVocabulary);
            assert_eq!(m.admission(Some(9), Some(3)), Admission::UnknownRow);
            assert_eq!(m.admission(Some(1), Some(0)), Admission::Shared);
            assert_eq!(m.admission(Some(5), Some(2)), Admission::Unique);
            assert_eq!(m.eligible().collect::<Vec<_>>(), vec![(2, 1, 2)]);
        }
    }
}
