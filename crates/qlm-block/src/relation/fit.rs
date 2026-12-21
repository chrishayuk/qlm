//! Fitting the relation read by expectation maximisation on texts and their answers.
//!
//! The latent state of an example is a choice (nothing, a stated quantity or a program), a binding of its slots to distinct quantities, and one link for the
//! Goal and for each bound quantity. The E step executes every program on every binding and keeps those whose value
//! is the answer; the M step takes expected counts and refits the link weights by ridge-penalised Newton steps.

use super::links::{candidates, probabilities, Anchor, Candidate, LinkConfig, Linking};
use super::read::{choices, options};
use super::table::{Choice, RelationTable};
use crate::invoke::Invocable;
use qlm_alu::{Alu, Value};
use qlm_wgraph::factorise::Cholesky;
use std::collections::BTreeMap;

/// A quantity of an example: its Token (sentence, position) and its value.
#[derive(Clone, Debug, PartialEq)]
pub struct Quantity {
    pub sentence: usize,
    pub position: usize,
    pub value: Value,
}

/// A text and its answer. Nothing else is given: no program, no operands, no roles.
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub sentences: Vec<Vec<String>>,
    pub quantities: Vec<Quantity>,
    /// The Goal's sentence.
    pub goal: usize,
    /// The number the text asks for. None: it asks for none.
    pub answer: Option<Value>,
}

/// The fit's bounds and estimates, all stated by the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitBounds {
    pub iterations: usize,
    /// Pseudo-count of the background in every role's words, and of each program in the prior.
    pub smoothing: f64,
    /// Ridge penalty of the link weights.
    pub ridge: f64,
    /// The most quantities an example may have.
    pub max_quantities: usize,
}

/// What the fit did.
#[derive(Clone, Debug, PartialEq)]
pub struct FitReport {
    /// log P(texts, answers) up to the background, each wording counted once, before each M step.
    pub log_likelihood: Vec<f64>,
    /// Examples no choice and binding explains: they give no evidence.
    pub unexplained: usize,
    /// Σ over the explained examples of how many (choice, binding) pairs explain each.
    pub explanations: usize,
}

struct Links {
    cands: Vec<Candidate>,
    words: Vec<String>,
}

struct Row {
    /// What the row counts for: 1 over the rows of its wording ([`wording`]).
    share: f64,
    goal: Links,
    quantities: Vec<Links>,
    /// (choice, the quantity in each slot).
    explained: Vec<(Choice, Vec<usize>)>,
}

/// The text with every quantity blanked. Rows of one wording count as one example together: the same words said again
/// with other numbers are not independent evidence about the words.
fn wording(e: &Example) -> Vec<Vec<Option<&str>>> {
    let mut text: Vec<Vec<Option<&str>>> = (e.sentences.iter())
        .map(|s| s.iter().map(|w| Some(w.as_str())).collect())
        .collect();
    for q in &e.quantities {
        text[q.sentence][q.position] = None;
    }
    text
}

fn row(e: &Example, caps: &[Invocable], alu: &Alu, c: &LinkConfig) -> Result<Row, String> {
    if e.goal >= e.sentences.len() {
        return Err(format!("the Goal's sentence {} is not in the text", e.goal));
    }
    if let Some(q) = (e.quantities.iter()).find(|q| {
        e.sentences
            .get(q.sentence)
            .is_none_or(|s| q.position >= s.len())
    }) {
        return Err(format!(
            "a quantity at ({}, {}) is not in the text",
            q.sentence, q.position
        ));
    }
    let marks = |s: usize| -> Vec<bool> {
        let mut m = vec![false; e.sentences[s].len()];
        for q in e.quantities.iter().filter(|q| q.sentence == s) {
            m[q.position] = true;
        }
        m
    };
    let links = |s: usize, a: Anchor| {
        let cands = candidates(a, &marks(s), c);
        let words = (cands.iter())
            .map(|x| e.sentences[s][x.position].clone())
            .collect();
        Links { cands, words }
    };
    let mut explained = Vec::new();
    for o in options(caps) {
        for b in choices(e.quantities.len(), o.arity()) {
            let args: Vec<Value> = b.iter().map(|&q| e.quantities[q].value.clone()).collect();
            if o.apply(&args, alu).is_some_and(|v| v == e.answer) {
                explained.push((o.choice(), b));
            }
        }
    }
    Ok(Row {
        share: 1.0,
        goal: links(e.goal, Anchor::Goal),
        quantities: (e.quantities.iter())
            .map(|q| links(q.sentence, Anchor::Quantity(q.position)))
            .collect(),
        explained,
    })
}

/// Fits the relation table on `examples`, over the programs `caps`. Refused: no example, a bound that is not
/// positive, a program given twice, an example outside its bounds, and examples none of which is explained.
pub fn fit_relations(
    examples: &[Example],
    caps: &[Invocable],
    alu: &Alu,
    config: LinkConfig,
    b: FitBounds,
) -> Result<(RelationTable, FitReport), String> {
    let positive = |x: f64| x > 0.0 && x.is_finite();
    if examples.is_empty() || caps.is_empty() {
        return Err("a relation fit needs examples and programs".into());
    }
    if b.iterations == 0 || !positive(b.smoothing) || !positive(b.ridge) {
        return Err("a relation fit needs iterations, smoothing and ridge above 0".into());
    }
    for (i, c) in caps.iter().enumerate() {
        c.check().map_err(|e| e.to_string())?;
        if caps[..i].iter().any(|d| d.id == c.id) {
            return Err(format!("program {} is given twice", c.id));
        }
    }
    let mut background: BTreeMap<String, u64> = BTreeMap::new();
    let mut rows = Vec::with_capacity(examples.len());
    let mut wordings: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (i, e) in examples.iter().enumerate() {
        if e.quantities.len() > b.max_quantities {
            return Err(format!(
                "example {i} has {} quantities, more than the {} allowed",
                e.quantities.len(),
                b.max_quantities
            ));
        }
        rows.push(row(e, caps, alu, &config).map_err(|x| format!("example {i}: {x}"))?);
        wordings.entry(wording(e)).or_default().push(i);
    }
    for (text, of) in &wordings {
        of.iter()
            .for_each(|&i| rows[i].share = 1.0 / of.len() as f64);
        for w in text.iter().flatten().flatten() {
            *background.entry(w.to_string()).or_default() += 1;
        }
    }
    let start = |background| {
        RelationTable::start(
            config,
            b.smoothing,
            options(caps).map(|o| o.choice()),
            background,
        )
    };
    let mut t = start(background);
    let mut report = FitReport {
        log_likelihood: Vec::new(),
        unexplained: rows.iter().filter(|r| r.explained.is_empty()).count(),
        explanations: rows.iter().map(|r| r.explained.len()).sum(),
    };
    if report.explanations == 0 {
        return Err("nothing explains any example".into());
    }
    for _ in 0..b.iterations {
        let mut next = start(t.background.clone());
        next.weights = t.weights.clone();
        let (mut ll, mut goal, mut quantity) = (0.0, Vec::new(), Vec::new());
        for r in rows.iter().filter(|r| !r.explained.is_empty()) {
            ll += expect(r, &t, &mut next, &mut goal, &mut quantity);
        }
        report.log_likelihood.push(ll);
        newton(&mut next.weights.goal, &goal, b.ridge, config.linking)?;
        newton(
            &mut next.weights.quantity,
            &quantity,
            b.ridge,
            config.linking,
        )?;
        t = next;
    }
    Ok((t, report))
}

/// An anchor's candidates, the expected use of each and the expected use of the anchor.
struct Expected<'a> {
    cands: &'a [Candidate],
    used: Vec<f64>,
    mass: f64,
}

impl<'a> Expected<'a> {
    fn none(cands: &'a [Candidate]) -> Self {
        Expected {
            cands,
            used: vec![0.0; cands.len()],
            mass: 0.0,
        }
    }
    /// The anchor was used with probability `p`, its links as `links` says.
    fn add(&mut self, p: f64, links: &[f64]) {
        self.mass += p;
        self.used
            .iter_mut()
            .zip(links)
            .for_each(|(u, l)| *u += p * l);
    }
}

/// One example's E step: its expected counts are added to `next`, its expected links to `goal` and `quantity`.
/// Returns its log-likelihood.
fn expect<'a>(
    r: &'a Row,
    t: &RelationTable,
    next: &mut RelationTable,
    goal: &mut Vec<Expected<'a>>,
    quantity: &mut Vec<Expected<'a>>,
) -> f64 {
    let linking = t.config.linking;
    let goal_p = probabilities(&t.weights.goal, &r.goal.cands, linking);
    let quantity_p: Vec<Vec<f64>> = (r.quantities.iter())
        .map(|l| probabilities(&t.weights.quantity, &l.cands, linking))
        .collect();
    let mut joint = Vec::with_capacity(r.explained.len());
    for (choice, binding) in &r.explained {
        let ratio: Vec<f64> = r
            .goal
            .words
            .iter()
            .map(|w| t.goal_ratio(*choice, w))
            .collect();
        let g = linking.evidence(&goal_p, &ratio);
        let slots: Vec<(f64, Vec<f64>)> = (binding.iter().enumerate())
            .map(|(slot, &q)| {
                let l = &r.quantities[q];
                let ratio: Vec<f64> = (l.words.iter().zip(&l.cands))
                    .map(|(w, c)| t.slot_ratio(*choice, slot, c.side, w))
                    .collect();
                linking.evidence(&quantity_p[q], &ratio)
            })
            .collect();
        let n = r.quantities.len();
        let bindings: usize = (0..binding.len()).map(|k| n - k).product();
        let p = t.choice_probability(*choice) / bindings as f64
            * g.0
            * slots.iter().map(|s| s.0).product::<f64>();
        joint.push((p, g.1, slots));
    }
    let z: f64 = joint.iter().map(|j| j.0).sum();
    let mut of_goal = Expected::none(&r.goal.cands);
    let mut of_quantity: Vec<Expected<'a>> = r
        .quantities
        .iter()
        .map(|l| Expected::none(&l.cands))
        .collect();
    for ((choice, binding), (p, g, slots)) in r.explained.iter().zip(&joint) {
        let post = r.share * p / z;
        *next.prior.entry(*choice).or_default() += post;
        of_goal.add(post, g);
        let words = next.goal.entry(*choice).or_default();
        for (w, x) in r.goal.words.iter().zip(g) {
            words.add(w, post * x);
        }
        for (slot, (&q, (_, s))) in binding.iter().zip(slots).enumerate() {
            of_quantity[q].add(post, s);
            let l = &r.quantities[q];
            for ((w, c), x) in l.words.iter().zip(&l.cands).zip(s) {
                (next.slot.entry((*choice, slot, c.side)).or_default()).add(w, post * x);
            }
        }
    }
    goal.push(of_goal);
    quantity.extend(of_quantity);
    r.share * z.ln()
}

/// The expected log-probability of the links, less the ridge penalty.
fn objective(w: &[f64], rows: &[Expected<'_>], ridge: f64, linking: Linking) -> f64 {
    let term = |x: f64, p: f64| if x > 0.0 { x * p.ln() } else { 0.0 };
    let fit: f64 = (rows.iter())
        .flat_map(|r| {
            (probabilities(w, r.cands, linking).into_iter().zip(&r.used)).map(|(p, &u)| {
                match linking {
                    Linking::OneWord => term(u, p),
                    Linking::EachWord => term(u, p) + term(r.mass - u, 1.0 - p),
                }
            })
        })
        .sum();
    fit - ridge / 2.0 * w.iter().map(|x| x * x).sum::<f64>()
}

/// Newton steps of one M step: the objective is concave, and a step that does not raise it is halved.
const NEWTON_STEPS: usize = 4;
const HALVINGS: usize = 12;

fn newton(
    w: &mut Vec<f64>,
    rows: &[Expected<'_>],
    ridge: f64,
    linking: Linking,
) -> Result<(), String> {
    let n = w.len();
    for _ in 0..NEWTON_STEPS {
        let mut grad: Vec<f64> = w.iter().map(|x| -ridge * x).collect();
        let mut h = vec![0.0; n * n];
        (0..n).for_each(|i| h[i * n + i] = ridge);
        for r in rows {
            let mut mean = vec![0.0; n];
            for ((x, p), u) in r
                .cands
                .iter()
                .zip(probabilities(w, r.cands, linking))
                .zip(&r.used)
            {
                let curve = match linking {
                    Linking::OneWord => p,
                    Linking::EachWord => p * (1.0 - p),
                };
                for &i in &x.features {
                    grad[i] += u - r.mass * p;
                    mean[i] += p;
                    x.features
                        .iter()
                        .for_each(|&j| h[i * n + j] += r.mass * curve);
                }
            }
            if linking == Linking::OneWord {
                for i in 0..n {
                    for j in 0..n {
                        h[i * n + j] -= r.mass * mean[i] * mean[j];
                    }
                }
            }
        }
        let step = (Cholesky::factor(&h, n).and_then(|c| c.solve(&grad)))
            .map_err(|e| format!("the link weights' M step: {e:?}"))?;
        let now = objective(w, rows, ridge, linking);
        let mut scale = 1.0;
        let better = (0..HALVINGS).find_map(|_| {
            let to: Vec<f64> = w.iter().zip(&step).map(|(a, s)| a + scale * s).collect();
            scale /= 2.0;
            (objective(&to, rows, ridge, linking) > now).then_some(to)
        });
        match better {
            Some(to) => *w = to,
            None => break,
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "fit_tests.rs"]
mod tests;
