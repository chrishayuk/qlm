//! The read of a text: every choice on every binding, executed and scored from the anchors' links.

use super::links::{candidates, probabilities, Anchor};
use super::table::{Choice, Link, RelationTable};
use super::Example;
use crate::invoke::Invocable;
use qlm_alu::{Alu, Value};

/// The integer a word writes in digits, if it does.
pub fn numeral(word: &str) -> Option<Value> {
    let digits = word.strip_prefix('-').unwrap_or(word);
    let all = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    all.then(|| word.parse::<i64>().ok().map(Value::int))?
}

/// A choice as it is applied to quantities.
#[derive(Clone, Copy)]
pub enum Offered<'a> {
    Nothing,
    Stated,
    Program(&'a Invocable),
}

impl Offered<'_> {
    pub fn choice(&self) -> Choice {
        match self {
            Offered::Nothing => Choice::Nothing,
            Offered::Stated => Choice::Stated,
            Offered::Program(c) => Choice::Program(c.id),
        }
    }
    pub fn arity(&self) -> usize {
        match self {
            Offered::Nothing => 0,
            Offered::Stated => 1,
            Offered::Program(c) => c.arity(),
        }
    }
    /// What it answers on `args` (`Some(None)`: no number). None: the program is not defined there.
    pub fn apply(&self, args: &[Value], alu: &Alu) -> Option<Option<Value>> {
        match self {
            Offered::Nothing => Some(None),
            Offered::Stated => Some(args.first().cloned()),
            Offered::Program(c) => c.apply(args, alu).0.map(Some),
        }
    }
}

/// Every choice, in order: nothing, a stated quantity, then `caps`.
pub fn options(caps: &[Invocable]) -> impl Iterator<Item = Offered<'_>> {
    [Offered::Nothing, Offered::Stated]
        .into_iter()
        .chain(caps.iter().map(Offered::Program))
}

/// Every ordered choice of `k` distinct of `n`, in lexicographic order.
pub fn choices(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    for _ in 0..k {
        out = (out.iter())
            .flat_map(|p: &Vec<usize>| {
                (0..n)
                    .filter(|i| !p.contains(i))
                    .map(|i| [p.as_slice(), &[i]].concat())
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    out
}

/// One derivation of a text: a choice, the quantities in its slots, its answer and its probability.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub choice: Choice,
    pub binding: Vec<usize>,
    pub answer: Option<Value>,
    pub prob: f64,
}

/// The links of `anchor` in sentence `s` of `e`, with their probabilities under the table.
pub fn links_of(t: &RelationTable, e: &Example, s: usize, anchor: Anchor) -> Vec<Link> {
    let mut marks = vec![false; e.sentences[s].len()];
    for q in e.quantities.iter().filter(|q| q.sentence == s) {
        marks[q.position] = true;
    }
    let cands = candidates(anchor, &marks, &t.config);
    let p = probabilities(t.weights.of(anchor), &cands, t.config.linking);
    (cands.iter().zip(p))
        .map(|(c, weight)| Link {
            word: Some(e.sentences[s][c.position].clone()),
            side: c.side,
            weight,
        })
        .collect()
}

/// Every derivation from the anchors' links, most probable first (ties: choice order, then binding order). An
/// anchor without a link gives no evidence for or against. `values[i]` is the value of the quantity whose links are
/// `quantities[i]`.
pub fn readings(
    t: &RelationTable,
    goal: &[Link],
    quantities: &[Vec<Link>],
    values: &[Value],
    caps: &[Invocable],
    alu: &Alu,
) -> Vec<Reading> {
    let mut out = Vec::new();
    for o in options(caps) {
        let choice = o.choice();
        let bindings = choices(values.len(), o.arity());
        let share = t.choice_probability(choice) * t.goal_evidence(choice, goal).unwrap_or(1.0)
            / bindings.len().max(1) as f64;
        for binding in bindings {
            let args: Vec<Value> = binding.iter().map(|&q| values[q].clone()).collect();
            let Some(answer) = o.apply(&args, alu) else {
                continue;
            };
            let prob = (binding.iter().enumerate())
                .map(|(slot, &q)| t.slot_evidence(choice, slot, &quantities[q]).unwrap_or(1.0))
                .product::<f64>()
                * share;
            out.push(Reading {
                choice,
                binding,
                answer,
                prob,
            });
        }
    }
    let z: f64 = out.iter().map(|r| r.prob).sum();
    out.iter_mut().for_each(|r| r.prob /= z);
    out.sort_by(|a, b| b.prob.total_cmp(&a.prob));
    out
}

/// P(answer): the readings' probabilities summed by answer, most probable first (ties: the order of the readings).
pub fn answers(readings: &[Reading]) -> Vec<(Option<Value>, f64)> {
    let mut out: Vec<(Option<Value>, f64)> = Vec::new();
    for r in readings {
        match out.iter_mut().find(|a| a.0 == r.answer) {
            Some(a) => a.1 += r.prob,
            None => out.push((r.answer.clone(), r.prob)),
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}
