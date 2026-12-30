//! What a declared feature says of a word the text has used, and of the pending position.
use super::seen::Seen;
use crate::cycle::Selection;
use crate::declared::{EngineInput, Feature, Measure, Outcome, Pick, Quantity, Reach};
use crate::occurrence::ReadError;
use knotrail::Id;
use std::cell::RefCell;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
pub(crate) struct Subject {
    pub form: Option<Id>,
    pub rarity: Option<f64>,
    pub base: Option<f64>,
    pub native_odds: Option<f64>,
}

pub(crate) struct Features<'a> {
    pub seen: &'a Seen,
    pub uses: &'a BTreeMap<Id, Vec<usize>>,
    /// How far back a match is followed.
    pub depth: usize,
    /// The Tokens of the open Sentence, and the Sentences after a Token's, as declarations say them.
    pub open: Reach,
    pub later: Measure,
    /// The use last picked: the place, and its match where that chose it.
    pub picked: RefCell<Option<(Option<Id>, bool, Option<usize>)>>,
}

const UNREAD: &str = "a feature the text runtime does not read yet";

impl Features<'_> {
    pub fn value(&self, f: &Feature, of: &Subject) -> Result<Outcome, ReadError> {
        let count = |n: usize| f.shape.of_count(n as u64);
        Ok(match &f.of {
            Quantity::Unit => f.shape.of_real(1.0),
            Quantity::Input(input) => {
                let x = match input {
                    EngineInput::Rarity => of.rarity,
                    EngineInput::Base => of.base,
                    EngineInput::NativeOdds => of.native_odds,
                };
                f.shape
                    .of_real(x.ok_or("a feature reads an input that is not known here")?)
            }
            Quantity::Product(a, b) => match (self.value(a, of)?, self.value(b, of)?) {
                (Outcome::Value(x), Outcome::Value(y)) => f.shape.of_real(x * y),
                _ => Outcome::Absent,
            },
            Quantity::Distinct { .. } => count(self.uses.len()),
            Quantity::Count(Reach::Uses { .. }) => count(self.of(of).len()),
            Quantity::Count(reach) if *reach == self.open => {
                count(self.seen.tokens.len() - self.seen.open)
            }
            Quantity::Measure {
                reach,
                pick,
                measure,
            } => match self.pick(reach, pick, of)? {
                Some(at) => count(self.measure(measure, at)?),
                None => Outcome::Absent,
            },
            _ => return Err(UNREAD.into()),
        })
    }

    fn of(&self, subject: &Subject) -> &[usize] {
        let uses = subject.form.and_then(|f| self.uses.get(&f));
        uses.map_or(&[], Vec::as_slice)
    }

    fn pick(&self, reach: &Reach, pick: &Pick, of: &Subject) -> Result<Option<usize>, ReadError> {
        let subject = match reach {
            Reach::Uses { .. } => of.form,
            Reach::Linked { .. } => None,
            Reach::Path(_) => return Err(UNREAD.into()),
        };
        let longest = matches!(pick, Pick::Longest { .. });
        if let Some((s, l, at)) = *self.picked.borrow() {
            if (s, l) == (subject, longest) {
                return Ok(at);
            }
        }
        let at = match subject {
            Some(_) => self.best(self.of(of).iter().copied(), longest),
            None => self.best(self.uses.values().flatten().copied(), longest),
        };
        *self.picked.borrow_mut() = Some((subject, longest, at));
        Ok(at)
    }

    fn best(&self, places: impl Iterator<Item = usize>, longest: bool) -> Option<usize> {
        if !longest {
            return places.max();
        }
        let runs = places.map(|at| (self.seen.matched(at, self.depth).0, at));
        let best = Selection::ranked(runs, 1, |r| *r).pop();
        best.filter(|r| r.0 > 0).map(|r| r.1)
    }

    fn measure(&self, measure: &Measure, at: usize) -> Result<usize, ReadError> {
        Ok(match measure {
            Measure::Steps => self.seen.tokens.len() - at,
            Measure::Match { .. } => self.seen.matched(at, self.depth).0,
            Measure::MatchCrossesBoundary { .. } => {
                usize::from(self.seen.matched(at, self.depth).1)
            }
            m if *m == self.later => self.seen.sentences - 1 - self.seen.tokens[at].sentence,
            _ => return Err(UNREAD.into()),
        })
    }
}

/// `weight · value / scale` needs the value over its scale; nothing reached counts as zero.
pub(crate) fn scaled(outcome: Outcome, scale: f64) -> f64 {
    match outcome {
        Outcome::Value(v) => v / scale,
        Outcome::Absent => 0.0,
    }
}
