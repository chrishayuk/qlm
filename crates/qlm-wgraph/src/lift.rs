//! Lift tables (learned addressing) and lift counting, sequential and parallel.

use crate::basics::{smoothing, Token, Value};
use crate::*;
use indexmap::IndexMap;
use std::collections::HashMap;
use std::sync::Arc;

/// A learned lift table: (query value, key value) -> lift. Only lifts above 1 address.
#[derive(Clone, Debug, Default)]
pub struct LiftTable {
    pub map: IndexMap<(Value, Value), f64>,
}

/// A lift table indexed by query value: the key values whose lift exceeds 1.
#[derive(Clone, Debug, Default)]
pub(crate) struct LiftRows {
    pub(crate) rows: HashMap<Value, Vec<(Value, f64)>>,
}

impl LiftRows {
    pub(crate) fn new(t: &LiftTable) -> Self {
        let mut rows: HashMap<Value, Vec<(Value, f64)>> = HashMap::new();
        for (&(q, k), &l) in &t.map {
            if l > 1.0 {
                rows.entry(q).or_default().push((k, l));
            }
        }
        LiftRows { rows }
    }
}

impl LiftTable {
    pub fn get(&self, q: Value, k: Value) -> Option<f64> {
        self.map.get(&(q, k)).copied()
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}
/// The lift table for a new pass (q, k), earlier passes fixed, counted on sample stories
/// (each story a list of sentences, each a list of tokens without the end token).
/// Equal to the reference's `wgraph.count_lift`.
#[allow(clippy::too_many_arguments)]
pub fn count_lift(
    stories: &[Vec<Vec<Token>>],
    ops: &[Op],
    lifts: &[LiftTable],
    q: &str,
    k: &str,
    cls: &[Value],
    end: Token,
    frozen: bool,
) -> LiftTable {
    try_count_lift(stories, ops, lifts, q, k, cls, end, frozen, false)
        .expect("valid static graph program")
}

/// `count_lift` with stories counted in parallel (`threads` 0: all cores). Each story's
/// counts are merged in story order, so the result is deterministic and has the reference's
/// key order; its sums are grouped by story, so values may differ from the sequential
/// reference in the last bits.
#[allow(clippy::too_many_arguments)]
pub fn count_lift_parallel(
    stories: &[Vec<Vec<Token>>],
    ops: &[Op],
    lifts: &[LiftTable],
    q: &str,
    k: &str,
    cls: &[Value],
    end: Token,
    frozen: bool,
) -> LiftTable {
    try_count_lift(stories, ops, lifts, q, k, cls, end, frozen, true)
        .expect("valid static graph program")
}

/// Validate every operation and both query names before starting any story or worker.
#[allow(clippy::too_many_arguments)]
pub fn try_count_lift(
    stories: &[Vec<Vec<Token>>],
    ops: &[Op],
    lifts: &[LiftTable],
    q: &str,
    k: &str,
    cls: &[Value],
    end: Token,
    frozen: bool,
    parallel: bool,
) -> Result<LiftTable, StateError> {
    use rayon::prelude::*;
    let mut prog = Program::try_new(
        ops,
        lifts.to_vec(),
        cls.to_vec(),
        end,
        frozen,
        Predict::Final,
    )?;
    let (qt, kt) = Arc::get_mut(&mut prog)
        .expect("fresh program")
        .types
        .try_pair(q, k)?;
    if !parallel {
        let mut hits: IndexMap<(Value, Value), f64> = IndexMap::new();
        let mut trials: IndexMap<(Value, Value), f64> = IndexMap::new();
        for story in stories {
            count_story(&prog, story, qt, kt, &mut hits, &mut trials);
        }
        return Ok(finish_lift(&hits, &trials));
    }

    let parts: Vec<(IndexMap<(Value, Value), f64>, IndexMap<(Value, Value), f64>)> = stories
        .par_iter()
        .map(|story| {
            let (mut h, mut t) = (IndexMap::new(), IndexMap::new());
            count_story(&prog, story, qt, kt, &mut h, &mut t);
            (h, t)
        })
        .collect();
    let mut hits: IndexMap<(Value, Value), f64> = IndexMap::new();
    let mut trials: IndexMap<(Value, Value), f64> = IndexMap::new();
    for (h, t) in parts {
        for (key, x) in t {
            *trials.entry(key).or_insert(0.0) += x;
        }
        for (key, x) in h {
            *hits.entry(key).or_insert(0.0) += x;
        }
    }
    Ok(finish_lift(&hits, &trials))
}

fn count_story(
    prog: &Arc<Program>,
    story: &[Vec<Token>],
    qt: crate::basics::TypeId,
    kt: crate::basics::TypeId,
    hits: &mut IndexMap<(Value, Value), f64>,
    trials: &mut IndexMap<(Value, Value), f64>,
) {
    let end = prog.end;
    let mut g = Graph::from_program(Arc::clone(prog));

    let toks: Vec<Token> = story
        .iter()
        .flat_map(|s| s.iter().copied().chain(std::iter::once(end)))
        .collect();
    for (t, &tok) in toks.iter().enumerate() {
        if t >= 2 {
            g.run();
            let qn = g.current().expect("a token was added");
            let qf = g.nodes[qn].get(qt).cloned().unwrap_or_default();
            for n in 0..qn {
                let succ = g.nodes[n].succ;
                if let Some(kf) = g.nodes[n].get(kt) {
                    for (&kv, &kw) in kf {
                        for (&qv, &qw) in &qf {
                            *trials.entry((qv, kv)).or_insert(0.0) += qw * kw;
                            if succ == Some(tok) {
                                *hits.entry((qv, kv)).or_insert(0.0) += qw * kw;
                            }
                        }
                    }
                }
            }
        }
        g.add(tok);
    }
}

fn finish_lift(
    hits: &IndexMap<(Value, Value), f64>,
    trials: &IndexMap<(Value, Value), f64>,
) -> LiftTable {
    let a = smoothing::ALPHA;
    let sh = py_sum(hits.values().copied());
    let st = py_sum(trials.values().copied());
    let h0 = sh / f64::max(st, 1e-12);
    let mut map = IndexMap::new();
    if h0 > 0.0 {
        for (&key, &m) in trials {
            let h = hits.get(&key).copied().unwrap_or(0.0);
            let r = (h + a * h0) / (m + a);
            if r > h0 {
                map.insert(key, r / h0);
            }
        }
    }
    LiftTable { map }
}
