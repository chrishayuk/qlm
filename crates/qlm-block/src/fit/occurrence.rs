//! Bounded forward minimum-description-length selection. The same observed
//! prefix graph and occurrence selection serve every candidate. No model,
//! ledger or policy decisions are input to the search.
use crate::occurrence::{
    Condition, Observation, Policy, Read, Rule, ADDRESSES, NAME, SIDE, WEIGHTS,
};
use crate::sections::{write_native, CompositionStage, NativeModel, Sections};
use crate::{AttentionConfig, Composition, Model};
use qlm_format::{native::POLICY_KEYS, Array, NativeHashes};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Limits {
    pub documents: usize,
    pub tokens: usize,
    pub paths: usize,
    pub trials: usize,
    pub rules: usize,
    pub positions: usize,
    pub symbols: usize,
}
#[derive(Debug, PartialEq)]
pub enum Refusal {
    Limit(&'static str),
    Empty,
    Cancelled,
    InvalidPrior,
    Engine(String),
    Sink,
}
type Result<T> = std::result::Result<T, Refusal>;
impl From<String> for Refusal {
    fn from(e: String) -> Self {
        Self::Engine(e)
    }
}
impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Engine(e.to_string())
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub ordinal: usize,
    pub round: usize,
    pub stage: &'static str,
    pub policy: Policy,
    pub loss: f64,
    pub bits: usize,
}
impl Trial {
    fn cost(&self) -> f64 {
        self.loss + self.bits as f64
    }
}
struct Search<'a> {
    obs: Vec<(Observation, usize)>,
    base: Vec<f64>,
    bits: usize,
    symbols: usize,
    limits: Limits,
    trials: usize,
    cancel: &'a dyn Fn() -> bool,
    record: &'a mut dyn FnMut(&Trial) -> bool,
}
fn keep(best: &mut Option<Trial>, t: Trial) {
    if best.as_ref().is_none_or(|old| t.cost() < old.cost()) {
        *best = Some(t)
    }
}
impl Search<'_> {
    fn score(&mut self, p: Policy, stage: &'static str) -> Result<Trial> {
        if self.trials >= self.limits.trials {
            return Err(Refusal::Limit("trials"));
        }
        let mut loss = 0.;
        for (obs, y) in &self.obs {
            if (self.cancel)() {
                return Err(Refusal::Cancelled);
            }
            let row = obs.predict(&p, &self.base, |_| {})?;
            loss -= row[*y] / std::f64::consts::LN_2;
        }
        if !loss.is_finite() || loss < 0. {
            return Err(Refusal::InvalidPrior);
        }
        // Kind, address and weight. A trigger adds recency and a lexical id.
        let literal = (usize::BITS - (self.symbols - 1).leading_zeros()) as usize;
        let bits = self.bits
            + p.rules
                .iter()
                .map(|r| 10 + usize::from(r.when.is_some()) * (2 + literal))
                .sum::<usize>()
            + usize::from(p.veto.is_some()) * (7 + 2 + literal);
        self.trials += 1;
        let t = Trial {
            ordinal: self.trials,
            round: match stage {
                "empty" | "plain" => 0,
                "add" => p.rules.len() - 1,
                "drop" => p.rules.len() + 1,
                _ => p.rules.len(),
            },
            stage,
            policy: p,
            loss,
            bits,
        };
        if !(self.record)(&t) {
            return Err(Refusal::Sink);
        }
        Ok(t)
    }
    fn additions(&mut self, p: &Policy, first: bool) -> Result<Trial> {
        let mut best = None;
        for address in 0..ADDRESSES {
            for weight in 0..WEIGHTS.len() {
                let n = if first { 1 } else { 3 * self.symbols };
                for i in 0..n {
                    let when = (!first).then_some(Condition {
                        back: i / self.symbols,
                        symbol: (i % self.symbols) as u32,
                    });
                    let mut candidate = p.clone();
                    candidate.rules.push(Rule {
                        address,
                        weight,
                        when,
                    });
                    keep(
                        &mut best,
                        self.score(candidate, if first { "plain" } else { "add" })?,
                    );
                }
            }
        }
        best.ok_or(Refusal::Empty)
    }
    fn run(&mut self) -> Result<(Trial, &'static str)> {
        let mut winner = self.score(Policy::default(), "empty")?;
        let mut cur = self.additions(&Policy::default(), true)?;
        loop {
            let mut veto = None;
            for target in 0..cur.policy.rules.len() {
                for back in 0..3 {
                    for symbol in 0..self.symbols {
                        let mut p = cur.policy.clone();
                        p.veto = Some((
                            target,
                            Condition {
                                back,
                                symbol: symbol as u32,
                            },
                        ));
                        keep(&mut veto, self.score(p, "veto")?);
                    }
                }
                let mut p = cur.policy.clone();
                p.rules.remove(target);
                self.score(p, "drop")?;
            }
            for t in [cur.clone(), veto.ok_or(Refusal::Empty)?] {
                if t.cost() < winner.cost() {
                    winner = t;
                }
            }
            if cur.policy.rules.len() == self.limits.rules {
                return Err(Refusal::Limit("rules"));
            }
            let next = self.additions(&cur.policy, false)?;
            if next.cost() >= cur.cost() {
                return Ok((winner, "local_exhaustion"));
            }
            cur = next;
        }
    }
}
fn policies() -> Value {
    Value::Object(
        POLICY_KEYS
            .iter()
            .map(|&k| (k.into(), Value::Null))
            .collect(),
    )
}
fn sections(read: Read) -> Sections {
    Sections {
        occurrences: Some(read),
        composition: vec![CompositionStage::Occurrences],
        ..Default::default()
    }
}
pub struct Acquired {
    model: NativeModel,
    read: Read,
    population: String,
    pub trials: usize,
    pub winner: Trial,
    pub stop: &'static str,
}
impl Acquired {
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String> {
        let p = self.model.provenance.clone();
        let hashes = NativeHashes {
            engine,
            population: self.population.clone(),
        };
        let provenance = BTreeMap::from([(NAME.into(), p.clone()), ("composition".into(), p)]);
        Ok(write_native(
            &self.model,
            &sections(self.read.clone()),
            policies(),
            &provenance,
            &[],
            &hashes,
            out,
            created,
        )?)
    }
}

/// A bias-only F0 readout. Its empirical prior reserves one class for
/// unenumerated spellings. No inherited parameters or attention.
fn base(counts: &BTreeMap<String, usize>, provenance: Value) -> Result<NativeModel> {
    let total = counts.values().sum::<usize>() as f64;
    let mut rest = 0.25;
    let mut vocab = Vec::new();
    let mut prior = Vec::new();
    for (word, &count) in counts.iter().filter(|(w, _)| !w.is_empty()) {
        let spelling = crate::occurrence::spelling_mass(word);
        rest -= spelling;
        prior.push((spelling + 0.5 * count as f64 / total).ln());
        vocab.push(word.clone());
    }
    if rest <= 0. {
        return Err(Refusal::InvalidPrior);
    }
    vocab.push("<other>".into());
    prior.push(rest.ln());
    prior.push((0.25 + 0.5 * counts[""] as f64 / total).ln());
    let n = prior.len();
    let mut weights = vec![0.; n];
    weights.extend(prior);
    let arrays = BTreeMap::from([
        ("ein".into(), Array::new(vec![n + 1, 1], vec![0.; n + 1])),
        ("eq1".into(), Array::new(vec![n + 1, 1], vec![0.; n + 1])),
        ("m".into(), Array::new(vec![1, 1], vec![0.])),
        ("bb".into(), Array::new(vec![4], vec![0.; 4])),
        ("w".into(), Array::new(vec![2, n], weights)),
    ]);
    let config = json!({"arm":"F0","d":1,"dq":0,"top":1,"bands":[1,3,7],"soft":1,"use_att":false,"use_memory":false,"memory_semantics":2,"attention":AttentionConfig::legacy(1).to_json()});
    Ok(NativeModel {
        vocab,
        arrays,
        ints: BTreeMap::new(),
        config: config.as_object().unwrap().clone(),
        provenance,
    })
}
pub fn acquire(
    raw: &str,
    limits: Limits,
    cancel: &dyn Fn() -> bool,
    record: &mut dyn FnMut(&Trial) -> bool,
) -> Result<Acquired> {
    if !(1..=31).contains(&limits.rules)
        || !(1..=64).contains(&limits.tokens)
        || !(1..=65536).contains(&limits.paths)
        || limits.symbols > u16::MAX as usize
    {
        return Err(Refusal::Limit("codec"));
    }
    let mut counts = BTreeMap::new();
    let mut docs = vec![];
    let mut positions = 0;
    for line in raw.lines() {
        if cancel() {
            return Err(Refusal::Cancelled);
        }
        if docs.len() >= limits.documents {
            return Err(Refusal::Limit("documents"));
        }
        let words = crate::occurrence::tokens(line);
        if words.is_empty() {
            return Err(Refusal::Empty);
        }
        positions += words.len() + 1;
        if words.len() > limits.tokens || positions > limits.positions {
            return Err(Refusal::Limit("positions"));
        }
        for w in &words {
            *counts.entry(w.clone()).or_insert(0) += 1;
            if counts.len() > limits.symbols {
                return Err(Refusal::Limit("symbols"));
            }
        }
        docs.push(words);
    }
    if docs.is_empty() {
        return Err(Refusal::Empty);
    }
    let symbols = counts.len();
    counts.insert(String::new(), docs.len());
    let population = format!("{:x}", Sha256::digest(raw.as_bytes()));
    let provenance = json!({"writer":"occurrence-read/1","sources":[{"path":"corpus","sha256":population}],"limits":limits});
    let model = base(&counts, provenance)?;
    let layer = crate::TextLayer::closed(model.vocab.clone())?;
    let width = layer.n_ids();
    let m = Arc::new(Model::from_checkpoint_base_only(
        &model.parts(Default::default(), policies()),
    )?);
    let mut read = Read {
        version: 1,
        policy: Policy::default(),
        max_tokens: limits.tokens,
        max_paths: limits.paths,
        width,
    };
    // Union of candidate write distances for frozen observations. No
    // candidate predictions, activations or winners are supplied.
    read.policy.rules = (0..SIDE)
        .map(|d| Rule {
            address: d * SIDE,
            weight: 0,
            when: None,
        })
        .collect();
    let composition = Composition::from_sections(sections(read.clone()), &model.vocab)?;
    let mut obs = Vec::new();
    let mut prior = None;
    for doc in docs {
        let mut s = composition.session(m.clone(), crate::Policy::Threshold, limits.tokens)?;
        for y in layer.ids(&doc)?.into_iter().chain([layer.end()]) {
            if cancel() {
                return Err(Refusal::Cancelled);
            }
            let lp = s.base().next_log_probs();
            if prior.as_ref().is_some_and(|v| v != &lp) {
                return Err(Refusal::InvalidPrior);
            }
            prior = Some(lp);
            let f = Observation::gather(&s.document().graph(), 0..ADDRESSES, limits.paths)?;
            obs.push((f, y as usize));
            if y != layer.end() {
                s.push_unscored_from(y, qlm_wgraph::Mode::Observed)?;
            }
        }
    }
    let bits = 40
        + 8 * serde_json::to_vec(&counts)
            .map_err(|_| Refusal::InvalidPrior)?
            .len();
    let mut search = Search {
        obs,
        base: prior.ok_or(Refusal::Empty)?,
        bits,
        symbols,
        limits,
        trials: 0,
        cancel,
        record,
    };
    let (winner, stop) = search.run()?;
    read.policy = winner.policy.clone();
    Ok(Acquired {
        model,
        read,
        population,
        trials: search.trials,
        winner,
        stop,
    })
}

#[cfg(test)]
#[path = "occurrence_tests.rs"]
mod tests;
