//! The relation read as an operator of the cycle: it writes mentions and role edges as words are accepted
//! ([`super::graph::settle`]) and moves probability to the answer's word where the read is sure enough.
//!
//! The Goal and its derivations are the read's own account ([`RelationRead`]) and are not written on the graph.

use super::graph::{self, observe, Observed, Words};
use super::read::{answers, readings, Reading};
use super::table::RelationTable;
use crate::cycle::{Operator, Output, Physical, Settlement};
use crate::invoke::Invocable;
use qlm_alu::{Alu, Value};
use qlm_program::capability::Id;
use qlm_program::template::ContentHasher;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

/// The content domain of the read; a change of its meaning is a new name.
const SEMANTICS: &str = "qlm-relation-read/1";

/// When the read answers, and its bounds: all stated by the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Offer {
    /// The least probability an answer is offered at, above 0.5: at most one answer reaches it.
    pub threshold: f64,
    /// The most quantities a document may hold and still be read.
    pub max_quantities: usize,
    /// The work one position's executions may take.
    pub max_work: u64,
}

/// The relation read of a document.
pub struct RelationStep {
    table: RelationTable,
    words: Words,
    caps: Vec<Invocable>,
    alu: Alu,
    offer: Offer,
    id: Id,
}

/// Why nothing is offered.
#[derive(Clone, Debug, PartialEq)]
pub enum Silent {
    /// No text yet.
    NoText,
    /// More quantities than the read is allowed.
    TooMany { found: usize, limit: usize },
    /// The programs could take more work than the read is allowed.
    Work { needed: u64, limit: u64 },
    /// A number of the text has no mention, so the operands are not all known.
    Unmentioned(usize),
    /// The most probable answer is "no number".
    AsksNothing,
    /// The best answer is below the threshold: the alternatives stay open.
    Ambiguous { best: Value, prob: f64 },
    /// The answer is not a word of the base vocabulary.
    Unsayable(Value),
}

/// The read of a position.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationRead {
    pub observed: Observed,
    /// Every derivation, most probable first.
    pub readings: Vec<Reading>,
    /// The answer offered: its value, its word and its probability.
    pub offer: Result<(Value, u32, f64), Silent>,
}

impl RelationStep {
    /// Refused: a threshold outside (0.5, 1], no quantity or work allowed, or an invalid program.
    pub fn new(
        table: RelationTable,
        words: Words,
        caps: Vec<Invocable>,
        alu: Alu,
        offer: Offer,
    ) -> Result<Self, String> {
        if !(offer.threshold > 0.5 && offer.threshold <= 1.0) {
            return Err(format!(
                "the offer threshold {} is not in (0.5, 1]",
                offer.threshold
            ));
        }
        if offer.max_quantities == 0 || offer.max_work == 0 {
            return Err("the relation read needs room for a quantity and work".into());
        }
        let mut h = ContentHasher::new(SEMANTICS);
        h.text(&format!("{table:?} {:?} {offer:?}", words.all()));
        for c in &caps {
            c.check().map_err(|e| e.to_string())?;
            c.id.bytes().iter().for_each(|&b| h.n(b.into()));
        }
        let id = h.finish();
        Ok(RelationStep {
            table,
            words,
            caps,
            alu,
            offer,
            id,
        })
    }

    /// The most work the programs can take on `n` quantities.
    fn needed(&self, n: usize) -> u64 {
        let bindings = |k: usize| (0..k).map(|i| n.saturating_sub(i) as u64).product::<u64>();
        (self.caps.iter()).fold(0, |w, c| {
            w.saturating_add(c.work.saturating_mul(bindings(c.arity())))
        })
    }

    /// Reads the graph at its newest Token.
    pub fn read(&self, g: &Graph) -> Result<RelationRead, String> {
        let silent = |observed, readings, why| RelationRead {
            observed,
            readings,
            offer: Err(why),
        };
        let Some(seen) = observe(g, &self.table, &self.words)? else {
            return Ok(silent(Observed::default(), vec![], Silent::NoText));
        };
        let (found, limit) = (seen.values.len(), self.offer.max_quantities);
        if found > limit {
            return Ok(silent(seen, vec![], Silent::TooMany { found, limit }));
        }
        let (needed, limit) = (self.needed(found), self.offer.max_work);
        if needed > limit {
            return Ok(silent(seen, vec![], Silent::Work { needed, limit }));
        }
        if seen.unmentioned > 0 {
            let n = seen.unmentioned;
            return Ok(silent(seen, vec![], Silent::Unmentioned(n)));
        }
        let all = readings(
            &self.table,
            &seen.goal,
            &seen.links,
            &seen.values,
            &self.caps,
            &self.alu,
        );
        let offer = match answers(&all).into_iter().next() {
            None | Some((None, _)) => Err(Silent::AsksNothing),
            Some((Some(best), prob)) if prob < self.offer.threshold => {
                Err(Silent::Ambiguous { best, prob })
            }
            Some((Some(v), prob)) => match self.words.id(&v.to_string()) {
                Some(id) => Ok((v, id, prob)),
                None => Err(Silent::Unsayable(v)),
            },
        };
        Ok(RelationRead {
            observed: seen,
            readings: all,
            offer,
        })
    }
}

impl Operator for RelationStep {
    fn content(&self) -> Id {
        self.id
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        let mut row = row.to_vec();
        if let Ok((_, word, p)) = self.read(g)?.offer {
            let rest = (1.0 - p).ln();
            row.iter_mut().for_each(|x| *x += rest);
            let x = row
                .get_mut(word as usize)
                .ok_or("the answer's word is outside the row")?;
            *x = (x.exp() + p).ln();
        }
        Ok(Output {
            row,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        self.offer.max_work
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            // the Tokens, their mentions and their forms
            nodes_read: 3 * n,
            held: 4 * n + self.words.len() as u64,
        }
    }
    fn derived_types(&self) -> Vec<String> {
        vec![graph::BEFORE.into(), graph::AFTER.into()]
    }
    /// The mention's edge, and one from a word to each quantity before it in its sentence. A sentence of more quantities
    /// than the read takes uses the document's own room, and is refused, typed, where that ends.
    fn token_room(&self) -> (usize, usize) {
        (0, 1 + self.offer.max_quantities)
    }
    fn settle(&self, g: &Graph, _: NodeId, word: u32) -> Result<Option<Settlement>, String> {
        let writes = graph::settle(g, &self.table, &self.words, word)?;
        Ok((!writes.is_empty()).then(|| Settlement {
            rows: vec![],
            writes,
        }))
    }
}
