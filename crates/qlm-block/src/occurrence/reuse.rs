//! A count-and-recency read over the document's own words: the second policy form of the occurrence read.
//!
//! Two steps decide the next word ([`Branches`]). The gate says how likely the word is one the document has used,
//! from the pending position alone ([`super::gate`]). Then, among the used words, `p(w)` is proportional to
//! `base(w) · exp(Σ weight · path(w))`; among the others the base's proportions stand. A used word is one with a
//! resolved occurrence. END is the text's structure and the unknown row pools many words, so neither is in a branch:
//! both keep the base's value bit for bit. A document with no used word leaves the row untouched.
//!
//! A path type counts once for a word however many occurrences witness it. The witnesses are kept in the evidence.
//! With [`Path::BaseLogp`] the base enters as `base^(1 + weight / scale)`.
//!
//! **Every value is a declared feature.** A path type and a gate input are names for supplied declarations
//! ([`Path::declaration`], [`Input::declaration`]); a policy may add declarations of its own
//! ([`Reuse::declared`]), which travel in the checkpoint. One evaluator reads them all
//! ([`crate::declared::Frame`]). The one exception is the pair of shifted controls ([`Path::control`]): the same
//! declaration read at a neighbouring candidate (DB-62: they stay until the owner decides the pinned refits).
use super::gate::Input;
pub use super::paths::Path;
#[cfg(test)]
use super::witness::sequence;
use super::{ReadError, NAME};
use crate::cycle::selection::{Branches, Partition};
use crate::cycle::{Operator, Output, Physical};
use crate::declared::{Declarations, Feature, Frame, Longest, Named, Outcome, Shared, Subject};
use crate::lexical::Rows;
use qlm_program::capability::Id;
use qlm_wgraph::{basics::NodeId, Graph};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const VERSION: u32 = 3;
/// The version of a policy that carries declarations of its own. One without them is spelled, and hashed, as before.
/// A section's version says which form reads it ([`super::form::Form::admitted`]), so no two forms share a number:
/// 4 is the program form's.
pub const VERSION_DECLARED: u32 = 5;
/// What evidence calls this policy form.
pub const FORM: &str = "count_and_recency";

/// Values held for one Token besides its path values: its place in the order and its use.
const PER_TOKEN: usize = 8;
/// Nodes the read traverses per Token: the Token, its form, its sentence and its predecessor.
const NODES_PER_TOKEN: u64 = 4;
/// Values held per Token only when the runs are read: its symbol in the sequence, its place among its form's
/// witnesses, and (at most one form per Token) a run's length, end flag and witness.
const RUN_PER_TOKEN: usize = 5 + qlm_wgraph::occurrence::RUN_VALUES;

/// One type of evidence with its supplied scale and its fitted weight: it adds `weight · value / scale`. A scale that
/// keeps the scaled value near one lets one ridge suit every weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weighted<T> {
    pub evidence: T,
    #[serde(with = "decimal")]
    pub scale: f64,
    #[serde(with = "decimal")]
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reuse {
    pub version: u32,
    pub text: String,
    pub width: usize,
    pub unknown: Option<u32>,
    pub max_tokens: usize,
    /// Words rarer than this probability in the statistics text count as this rare: a count of one or two is no
    /// evidence of how rare a word is.
    #[serde(with = "decimal")]
    pub rarity_floor: f64,
    /// The log-odds that the next word is a used one, from the pending position.
    pub gate: Vec<Weighted<Input>>,
    /// The most distinct words a document had at any position the gate was fitted on. Beyond it the gate
    /// extrapolates, and the evidence says so.
    pub fitted_words: usize,
    /// Which used word it is.
    pub paths: Vec<Weighted<Path>>,
    /// Declarations the policy adds to the named ones: more of what the gate sees, and more of what says which
    /// used word it is. Supplied by whoever wrote the policy; their weights are fitted like the others. Absent
    /// from a policy without them, which is then spelled, and hashed, as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub declared: Option<Declarations<Weighted<Named>>>,
    /// The most Tokens a copy run is traced back over: the caller's budget, required when a path or the gate reads
    /// the runs, and absent otherwise (so a policy without them is spelled, and hashed, as before).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_limit: Option<usize>,
    /// Each outcome's surprise in nats in the statistics text (a checkpoint array).
    #[serde(skip)]
    pub rarity: Vec<f64>,
    /// The outcome each form names: a cache of the frozen model, built through the resolver when the sections are
    /// loaded ([`crate::sections::Sections::attach_rows`]). Not part of the policy, so not compared.
    #[serde(skip)]
    pub(crate) rows: Arc<Rows>,
}

/// A distinct word of the document, with the Tokens that witness it and one value per path type of the policy,
/// then one per declared feature.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub word: u32,
    /// The form its witnesses share.
    pub form: NodeId,
    pub witnesses: Vec<NodeId>,
    pub values: Vec<f64>,
    /// Its copy run, when the policy reads the runs (else empty).
    pub run: Run,
}

/// What the read finds at the pending position.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// The document's distinct words in id order.
    pub candidates: Vec<Candidate>,
    /// The Tokens whose word is not known.
    pub unresolved: Vec<NodeId>,
    pub(crate) branches: Branches,
    /// How many different words the document has used.
    pub distinct_words: usize,
    /// One scaled value per gate input of the policy, then one per declared gate feature, when there is a choice to
    /// make.
    pub gate: Option<Vec<f64>>,
}

/// A candidate's copy run: how many Tokens just before the pending position equal the Tokens just before its best
/// witness, and whether those Tokens include a sentence end. Equal means the same form, or both END; a Token whose word
/// is not known equals nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Run {
    pub length: usize,
    pub crosses_end: bool,
    /// The witness whose stretch it is, when the run is not empty.
    pub witness: Option<NodeId>,
}

impl From<Option<Longest>> for Run {
    fn from(chosen: Option<Longest>) -> Self {
        chosen.map_or(Run::default(), |l| Run {
            length: l.length,
            crosses_end: l.crosses_boundary,
            witness: Some(l.witness),
        })
    }
}

/// One value the read evaluates: a declaration, its scale, and whether it is read at the neighbouring candidate.
struct Planned<'a> {
    feature: std::borrow::Cow<'a, Feature>,
    scale: f64,
    control: bool,
}

impl Planned<'_> {
    /// Absent is zero: no path type of this read distinguishes "nothing reached" from a count of none.
    fn scaled(&self, outcome: Outcome) -> f64 {
        match outcome {
            Outcome::Value(v) => v / self.scale,
            Outcome::Absent => 0.0,
        }
    }
}

/// The planned values read at one subject, and those read at another (the shifted controls'), each set evaluated
/// together ([`Shared`]).
fn shared<'a>(plan: &'a [Planned<'_>], control: bool) -> Shared<'a> {
    Shared::of(
        plan.iter()
            .filter(|p| p.control == control)
            .map(|p| &*p.feature),
    )
}

/// The scaled values in plan order, from the outcomes of each set in its own order.
fn in_plan(plan: &[Planned<'_>], own: Vec<Outcome>, controls: Vec<Outcome>) -> Vec<f64> {
    let (mut own, mut controls) = (own.into_iter(), controls.into_iter());
    let next = |p: &Planned<'_>| {
        let outcome = if p.control {
            controls.next()
        } else {
            own.next()
        };
        p.scaled(outcome.expect("one outcome for each planned value"))
    };
    plan.iter().map(next).collect()
}

fn planned(added: &[Weighted<Named>]) -> impl Iterator<Item = Planned<'_>> {
    added.iter().map(|w| Planned {
        feature: std::borrow::Cow::Borrowed(&w.evidence.feature),
        scale: w.scale,
        control: false,
    })
}

/// What evidence calls one type of evidence, as in checkpoints and requests.
pub fn name(evidence: impl Serialize) -> String {
    let v = serde_json::to_value(evidence).expect("a unit variant serialises");
    v.as_str().unwrap_or_default().into()
}

/// The fitted log score, or log-odds, of these values.
pub(crate) fn total<T>(weights: &[Weighted<T>], values: &[f64]) -> f64 {
    let terms = weights.iter().zip(values);
    terms.map(|(w, v)| w.weight * v).sum()
}

/// The non-zero contributions by name.
pub(crate) fn terms<T: Copy + Serialize>(
    weights: &[Weighted<T>],
    values: &[f64],
) -> BTreeMap<String, f64> {
    let used = weights.iter().zip(values).filter(|(_, v)| **v != 0.0);
    used.map(|(w, v)| (name(w.evidence), w.weight * v))
        .collect()
}

/// The non-zero contributions of a policy's own declarations, by the names it gave them.
fn added_terms<'a>(
    weights: &'a [Weighted<Named>],
    values: &'a [f64],
) -> impl Iterator<Item = (String, f64)> + 'a {
    let used = weights.iter().zip(values).filter(|(_, v)| **v != 0.0);
    used.map(|(w, v)| (w.evidence.name.clone(), w.weight * v))
}

/// No type twice, at least one, every scale positive and every weight a number.
pub(crate) fn declared<T: Copy + Ord>(weights: &[Weighted<T>]) -> bool {
    let distinct: BTreeSet<T> = weights.iter().map(|w| w.evidence).collect();
    !weights.is_empty()
        && distinct.len() == weights.len()
        && (weights.iter()).all(|w| w.weight.is_finite() && w.scale.is_finite() && w.scale > 0.0)
}

/// The same for declarations a policy adds: none nameless, none named twice or as `taken`, each a valid
/// declaration that `allowed` admits and that no name already stands for.
fn added(
    features: &[Weighted<Named>],
    taken: &[String],
    named: &[Feature],
    allowed: impl Fn(&Feature) -> bool,
) -> bool {
    let names: BTreeSet<&str> = features.iter().map(|w| w.evidence.name.as_str()).collect();
    names.len() == features.len()
        && features.iter().all(|w| {
            let Named { name, feature } = &w.evidence;
            !name.is_empty()
                && !taken.contains(name)
                && !named.contains(feature)
                && feature.check().is_ok()
                && allowed(feature)
                && w.weight.is_finite()
                && w.scale.is_finite()
                && w.scale > 0.0
        })
}

impl Reuse {
    pub(crate) fn header(value: &Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        // one spelling of each policy: a hashed manifest has no second form
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        let version = match &self.declared {
            None => VERSION,
            Some(_) => VERSION_DECLARED,
        };
        // one spelling: a policy that adds nothing has no declarations at all
        let empty = |d: &Declarations<_>| d.gate.is_empty() && d.paths.is_empty();
        let names = |all: Vec<String>, each: Vec<Feature>| (all, each);
        let (paths, path_features) = names(
            Path::ALL.iter().map(|&p| name(p)).collect(),
            Path::ALL.iter().filter_map(|p| p.declaration()).collect(),
        );
        let (inputs, input_features) = names(
            Input::ALL.iter().map(|&i| name(i)).collect(),
            Input::ALL.iter().map(|i| i.declaration()).collect(),
        );
        if self.version != version
            || self.declared.as_ref().is_some_and(empty)
            || !added(self.features(), &paths, &path_features, |f| !f.reads_odds())
            || !added(self.gate_features(), &inputs, &input_features, |f| {
                !f.reads_candidate()
            })
            || self.text != crate::spell::SENTENCES_1
            || self.width < 3
            || self.width > u32::MAX as usize
            || self.max_tokens == 0
            || !(self.rarity_floor > 0.0 && self.rarity_floor < 1.0)
            || !(declared(&self.gate) || (self.gate.is_empty() && !self.gate_features().is_empty()))
            // a policy may read declared paths only, but never nothing
            || !(declared(&self.paths) || (self.paths.is_empty() && !self.features().is_empty()))
            || self.unknown.is_some_and(|u| u as usize >= self.width - 1)
            // the trace-back bound is the caller's, and only where something reads the runs
            || self.reads_runs() != self.run_limit.is_some_and(|l| l > 0)
            || self.run_limit.is_some_and(|l| l == 0)
        {
            return Err("invalid reuse policy or limits".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        if width != self.width
            || self.rarity.len() != width
            || self
                .rarity
                .iter()
                .any(|r| !(0.0..=-self.rarity_floor.ln()).contains(r))
        {
            return Err("invalid reuse rarity table or width".into());
        }
        Ok(())
    }

    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        self.check(vocab.len() + 1)?;
        if crate::spell::unknown_row(vocab) != self.unknown {
            return Err("the reuse policy names another unknown word".into());
        }
        Ok(())
    }

    fn nodes_per_token(&self) -> u64 {
        // a relation a declaration adds is one more edge read at every Token
        let added = (self.relations().len() - 1) as u64 + self.path_links_per_token();
        NODES_PER_TOKEN + if self.reads_runs() { 3 } else { 0 } + added
    }

    /// The Token relations the read follows: the one its candidates come from, then any a declaration adds.
    fn relations(&self) -> Vec<&str> {
        let mut all = vec![crate::lexical::FORM];
        let declared = self.features().iter().chain(self.gate_features());
        for relation in declared.flat_map(|w| w.evidence.feature.relations()) {
            if !all.contains(&relation) {
                all.push(relation);
            }
        }
        all
    }

    /// The paths its declarations follow, each once.
    fn walks(&self) -> Vec<&crate::declared::Path> {
        let mut all = vec![];
        let declared = self.features().iter().chain(self.gate_features());
        for path in declared.flat_map(|w| w.evidence.feature.paths()) {
            if !all.contains(&path) {
                all.push(path);
            }
        }
        all
    }

    /// The most edges its paths follow at one position, for each Token of the document: each step up to one, once
    /// where the path is the same for every candidate and else once for each candidate there can be.
    fn path_links_per_token(&self) -> u64 {
        let each = |p: &&crate::declared::Path| {
            let times = if p.fixed() {
                1
            } else {
                self.max_tokens.min(self.width)
            };
            (p.size() * times) as u64
        };
        self.walks().iter().map(each).sum()
    }

    /// What the policy adds to what says which used word it is, and to what its gate sees.
    pub fn features(&self) -> &[Weighted<Named>] {
        self.declared.as_ref().map_or(&[], |d| &d.paths)
    }

    pub fn gate_features(&self) -> &[Weighted<Named>] {
        self.declared.as_ref().map_or(&[], |d| &d.gate)
    }

    /// How many values a candidate has.
    fn types(&self) -> usize {
        self.paths.len() + self.features().len()
    }

    fn plan(&self) -> Vec<Planned<'_>> {
        let named = self.paths.iter().map(|w| {
            let control = w.evidence.control();
            let read = control.unwrap_or(w.evidence).declaration();
            Planned {
                feature: std::borrow::Cow::Owned(
                    read.expect("a path or the path its control reads"),
                ),
                scale: w.scale,
                control: control.is_some(),
            }
        });
        named.chain(planned(self.features())).collect()
    }

    fn gate_plan(&self) -> Vec<Planned<'_>> {
        let named = self.gate.iter().map(|w| Planned {
            feature: std::borrow::Cow::Owned(w.evidence.declaration()),
            scale: w.scale,
            control: false,
        });
        named.chain(planned(self.gate_features())).collect()
    }

    /// A candidate's fitted log score from its values, and the gate's log-odds from its.
    pub(crate) fn score(&self, values: &[f64]) -> f64 {
        let (named, declared) = values.split_at(self.paths.len());
        match self.features().is_empty() {
            true => total(&self.paths, named),
            false => total(&self.paths, named) + total(self.features(), declared),
        }
    }

    fn log_odds(&self, values: &[f64]) -> f64 {
        let (named, declared) = values.split_at(self.gate.len());
        match self.gate_features().is_empty() {
            true => total(&self.gate, named),
            false => total(&self.gate, named) + total(self.gate_features(), declared),
        }
    }
    pub(crate) fn allowance(&self) -> crate::compose::StepAllowance {
        let base = crate::compose::StepAllowance::STANDARD;
        crate::compose::StepAllowance {
            // what physical() reads, so a document of the session's token budget is admitted
            nodes_per_token: base.nodes_per_token.max(self.nodes_per_token()),
            held_per_token: base.held_per_token.max(self.held_per_token()),
            ..base
        }
    }

    fn held_per_token(&self) -> u64 {
        let runs = if self.reads_runs() { RUN_PER_TOKEN } else { 0 };
        // each added relation holds a Token's node and its place; each path the nodes it reaches
        let added = 2 * (self.relations().len() - 1) + self.walks().len();
        (PER_TOKEN + self.types() + runs + added) as u64
    }

    /// Whether a path or the gate reads the copy runs.
    pub(crate) fn reads_runs(&self) -> bool {
        let declared = self.features().iter().chain(self.gate_features());
        self.paths.iter().any(|p| p.evidence.needs_runs())
            || self.gate.iter().any(|w| w.evidence == Input::LongestRun)
            || declared
                .into_iter()
                .any(|w| w.evidence.feature.reads_match())
    }

    /// The outcomes in neither branch.
    pub(crate) fn kept(&self) -> Vec<usize> {
        let unknown = self.unknown.map(|u| u as usize);
        unknown.into_iter().chain([self.width - 1]).collect()
    }

    /// The document's distinct words, and what the gate sees. A word outside the vocabulary is no outcome, so never
    /// a candidate.
    pub fn read(&self, g: &Graph, base: &[f64]) -> Result<Reading, ReadError> {
        self.prepare(g, base).map(|(found, _)| found)
    }

    fn prepare<'a>(
        &self,
        g: &Graph,
        base: &'a [f64],
    ) -> Result<(Reading, Partition<'a>), ReadError> {
        if base.len() != self.width || self.rarity.len() != self.width {
            return Err("reuse row or rarity width".into());
        }
        let reads_runs = self.reads_runs();
        let depth = self.run_limit.filter(|_| reads_runs);
        let (plan, gate_plan) = (self.plan(), self.gate_plan());
        let (own_values, control_values) = (shared(&plan, false), shared(&plan, true));
        let gate_values = shared(&gate_plan, false);
        let (relations, walks) = (self.relations(), self.walks());
        let mut frame = Frame::read(g, &relations, &walks, self.width, self.max_tokens, depth)?;
        let mut unresolved = frame.take_unresolved();
        let mut uses: Vec<_> = frame.groups().collect();
        let distinct_words = uses.len();
        let mut candidates = Vec::with_capacity(uses.len());
        // A shifted control takes the next form in order of first active
        // occurrence. Form allocation order carries no linguistic evidence.
        if reads_runs {
            uses.sort_unstable_by_key(|(_, u)| u.at[0]);
        }
        let rows = (self.rows.checked(self.width))
            .ok_or("the reuse read has no row index of its composition")?;
        for (i, &(form, u)) in uses.iter().enumerate() {
            // a spelled word has a form but no vocabulary row: the base gives it no probability to raise, so its
            // uses are reported with those whose word is not known
            let Some(word) = rows.row(g, form) else {
                if g.surface(form)
                    .is_none_or(|text| g.model_ref(form) != Some(crate::lexical::word_name(text)))
                {
                    return Err("a form of another vocabulary".into());
                }
                unresolved.extend(&u.nodes);
                continue;
            };
            let (rarity, base) = (self.rarity[word as usize], base[word as usize]);
            // a word the base rules out has no mass to raise, and the pooled row is no word
            if !base.is_finite() || self.unknown == Some(word) {
                continue;
            }
            let own = Subject {
                node: Some(form),
                rarity: Some(rarity),
                base: Some(base),
                native_odds: None,
            };
            let neighbour = Subject {
                node: Some(uses[(i + 1) % uses.len()].0),
                ..own
            };
            let controls = match control_values.is_empty() {
                true => vec![],
                false => frame.values(&control_values, &neighbour)?,
            };
            let values = in_plan(&plan, frame.values(&own_values, &own)?, controls);
            candidates.push(Candidate {
                word,
                form,
                witnesses: u.nodes.clone(),
                values,
                run: u.longest.into(),
            });
        }
        candidates.sort_by_key(|c| c.word);
        let scores = candidates
            .iter()
            .map(|c| (c.word as usize, self.score(&c.values)));
        let inputs = |native_odds| {
            let at = Subject {
                native_odds: Some(native_odds),
                ..Subject::default()
            };
            let outcomes = frame.values(&gate_values, &at)?;
            Ok::<_, ReadError>(in_plan(&gate_plan, outcomes, vec![]))
        };
        let support = crate::cycle::Selection::support(base, scores, Some(&self.kept()))
            .map_err(|_| ReadError::Invalid("the reuse read leaves no mass"))?;
        let branches = support.branches();
        let gate = branches.native_odds().map(inputs).transpose()?;
        Ok((
            Reading {
                candidates,
                unresolved,
                branches,
                distinct_words,
                gate,
            },
            support,
        ))
    }

    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        let (found, support) = self.prepare(g, base)?;
        let odds = found.gate.as_ref().map(|v| self.log_odds(v));
        crate::cycle::Selection::partition(support, odds)
            .map_err(|_| ReadError::Invalid("the reuse read leaves no mass"))
    }

    fn path_terms(&self, values: &[f64]) -> BTreeMap<String, f64> {
        let (named, declared) = values.split_at(self.paths.len());
        let mut all = terms(&self.paths, named);
        all.extend(added_terms(self.features(), declared));
        all
    }

    fn gate_terms(&self, values: &[f64]) -> BTreeMap<String, f64> {
        let (named, declared) = values.split_at(self.gate.len());
        let mut all = terms(&self.gate, named);
        all.extend(added_terms(self.gate_features(), declared));
        all
    }

    /// The row, the gate's contributions, and which uses gave each candidate which contribution.
    pub(crate) fn evidence(&self, g: &Graph, base: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        let (found, support) = self.prepare(g, base)?;
        let odds = found.gate.as_ref().map(|v| self.log_odds(v));
        let gate = found.gate.as_ref().map(|values| {
            json!({"log_odds": odds, "terms": self.gate_terms(values),
                "base_log_odds": found.branches.native_odds(), "distinct_words": found.distinct_words,
                "beyond_fit": found.distinct_words > self.fitted_words})
        });
        let candidate = |(c, &(_, score)): (&Candidate, &(usize, f64))| {
            let run = (self.reads_runs()).then(|| {
                json!({"length": c.run.length, "crosses_end": c.run.crosses_end, "witness": c.run.witness})
            });
            json!({"word": c.word, "form": c.form, "witnesses": c.witnesses, "run": run,
                "score": score, "terms": self.path_terms(&c.values)})
        };
        let candidates: Vec<Value> = found
            .candidates
            .iter()
            .zip(support.scores())
            .map(candidate)
            .collect();
        let row = crate::cycle::Selection::partition(support, odds)
            .map_err(|_| ReadError::Invalid("the reuse read leaves no mass"))?;
        Ok((
            row,
            json!({"form": FORM, "gate": gate, "candidates": candidates, "unresolved": found.unresolved}),
        ))
    }
}

impl Operator for Reuse {
    fn occurrences(&self) -> Option<qlm_wgraph::occurrence::Demand> {
        self.run_limit.map(|depth| qlm_wgraph::occurrence::Demand {
            width: self.width,
            input_width: self.width,
            limit: self.max_tokens,
            depth,
        })
    }
    fn requirements(&self) -> (crate::compose::StepAllowance, u64) {
        (self.allowance(), 0)
    }

    fn content(&self) -> Id {
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(&(NAME, self)).expect("a plain policy serialises"));
        self.rarity.iter().for_each(|r| h.update(r.to_le_bytes()));
        Id::from_bytes(h.finalize().into())
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        Ok(Output {
            row: self.predict(g, row)?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        // A run checks the source order once, then up to run_limit pairs per witness.
        let trace = match (self.reads_runs(), self.run_limit) {
            (true, Some(limit)) => self.max_tokens * (1 + limit.min(self.max_tokens)),
            _ => 0,
        };
        // one pass over the Tokens for the order and each added relation, and one per value
        let passes = self.relations().len() + self.types();
        (self.max_tokens * passes + 2 * self.width + trace) as u64
            + self.max_tokens as u64 * self.path_links_per_token()
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: self.nodes_per_token() * n,
            held: n * self.held_per_token() + 2 * self.width as u64,
        }
    }
}

#[cfg(test)]
#[path = "reuse_declared_tests.rs"]
mod declared_tests;
#[cfg(test)]
#[path = "reuse_path_tests.rs"]
mod path_tests;
#[cfg(test)]
#[path = "reuse_shared_tests.rs"]
mod shared_tests;
#[cfg(test)]
#[path = "reuse_tests.rs"]
mod tests;

/// Reals travel as their shortest exact decimal string.
pub(crate) mod decimal {
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        format!("{x:?}").serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        String::deserialize(d)?.parse().map_err(D::Error::custom)
    }
}
