//! The weights of a program read ([`crate::occurrence::program`]) over a frozen checkpoint, by expectation
//! maximisation.
//!
//! The members are supplied: their capabilities, symbols and limits are the parent's, unchanged. Only `lambda` and the
//! shares `pi_i` are fitted. Nothing here acquires a program.
//!
//! **Population.** Every position of every document that has a Token before it: each word after the first, then the
//! end. (A program reads the document's Tokens; before the first there are none, and `qlm run` never reads there
//! either.) A position is read exactly as `qlm run` reads a prompt: the prefix before it is bound ([`crate::occurrence::Form::bind_prefix`]), pushed into a session of
//! the parent's composition, and the row the program read receives is observed ([`crate::ComposedSession`]'s
//! occurrence input). A word the prefix has not met is the residual class. Each member's decision is then computed once
//! over the same graph and kept with the position: the iterations reuse it.
//!
//! **Model.** A source is drawn: the row below with `1 - lambda`, member `i` with `lambda pi_i`. A member that
//! decided gives its word; one that abstained gives the row below. Its likelihood is the read's row
//! ([`mixture::probability`], tested against [`mixture::mix`]). The base's responsibility at a position is its own and
//! that of the members that abstained there, so the latent source is one of the base and the members that decided.
//!
//! **EM.** From `lambda = 1/2` and equal shares. E step: responsibilities from the frozen base probability and the
//! decisions. M step: `lambda` is the members' mean responsibility, each share its part of it. Iterations stop when
//! the mean log likelihood rises by at most the tolerance, or at the iteration limit; the fit says which.
mod em;
pub use em::{em, log_likelihood, Criterion, Estimate, Limits, Position, Progress, Score};

use crate::occurrence::program::{Policy as Declared, Program, Weights};
use crate::occurrence::{Form, RESIDUAL};
use crate::sections::{native::MODEL_PROVENANCE, write_native, CompositionStage, NativeModel};
use crate::{Composition, Model, Policy, Sections, TextLayer};
use qlm_format::native::{HASH_POPULATION, POLICIES};
use qlm_format::{sha256_hex, Checkpoint, NativeHashes};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const WRITER: &str = concat!("qlm-block/fit/programs ", env!("CARGO_PKG_VERSION"));

#[derive(Debug)]
pub enum Refusal {
    Format(qlm_format::Error),
    /// The parent's composition does not end in a program read.
    Composition(&'static str),
    Session(String),
    /// No documents, or a document without words.
    Empty,
    /// A document is among both the fit and the check documents.
    Overlap(usize),
    /// A caller's budget is spent.
    Limit(&'static str),
    InvalidSettings,
    Cancelled,
    NonFinite,
    /// The fitted weights leave the open interval a policy admits: the members explain everything, or nothing.
    Boundary(Weights),
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "program read fit: {self:?}")
    }
}
impl std::error::Error for Refusal {}
impl From<qlm_format::Error> for Refusal {
    fn from(e: qlm_format::Error) -> Self {
        Self::Format(e)
    }
}
type Result<T> = std::result::Result<T, Refusal>;

/// A parent checkpoint whose composition ends in a program read, opened for the fit.
pub struct Parent {
    checkpoint: Checkpoint,
    sections: Sections,
    model: Model,
    composition: Composition,
    text: TextLayer,
    read: Form,
}

impl Parent {
    pub fn open(path: &Path) -> Result<Self> {
        let checkpoint = Checkpoint::open(path)?;
        let mut sections = Sections::from_checkpoint(&checkpoint)?;
        if !matches!(sections.occurrences, Some(Form::Program(_)))
            || sections.composition.last() != Some(&CompositionStage::Occurrences)
        {
            return Err(Refusal::Composition("it does not end in a program read"));
        }
        let text = TextLayer::for_sections(checkpoint.vocab.clone(), &sections)
            .map_err(Refusal::Session)?;
        let read = sections
            .occurrences
            .clone()
            .ok_or(Refusal::Composition("no read"))?;
        let model_sections = std::mem::take(&mut sections.model);
        let composition = Composition::from_sections(sections.clone(), &checkpoint.vocab)
            .map_err(Refusal::Session)?
            .of_checkpoint(&checkpoint.id);
        let model = Model::from_checkpoint_base_only_with(&checkpoint, model_sections.clone())?;
        sections.model = model_sections;
        Ok(Self {
            checkpoint,
            sections,
            model,
            composition,
            text,
            read,
        })
    }

    pub fn read(&self) -> &Program {
        match &self.read {
            Form::Program(p) => p,
            _ => unreachable!("opened with a program read"),
        }
    }

    /// Every position of `docs`, in document order.
    pub fn observe(
        &self,
        docs: &[String],
        limit: usize,
        cancel: &dyn Fn() -> bool,
        report: &dyn Fn(Progress),
    ) -> Result<Vec<Position>> {
        if docs.is_empty() {
            return Err(Refusal::Empty);
        }
        let mut out = Vec::new();
        for doc in docs {
            self.document(doc, &mut out, limit, cancel)?;
            report(Progress::Observed {
                positions: out.len(),
            });
        }
        Ok(out)
    }

    fn document(
        &self,
        doc: &str,
        out: &mut Vec<Position>,
        limit: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        let session = |e: String| Refusal::Session(e);
        let words = self.text.tokens(doc);
        if words.is_empty() {
            return Err(Refusal::Empty);
        }
        let n = words.len();
        let mut i = 1;
        // each prefix is bound as qlm run binds a prompt; the binding holds until a word it does not know is met
        loop {
            let prefix = words[..i].join(" ");
            if self.text.tokens(&prefix) != words[..i] {
                return Err(Refusal::Session(
                    "a document whose words do not join back".into(),
                ));
            }
            let bound = (self.read.bind_prefix(&self.model, &self.text, &prefix))
                .map_err(|e| session(e.to_string()))?;
            let (model, composition, text, read) = match &bound {
                Some(b) => (&b.model, &b.composition, &b.text, &b.read),
                None => (&self.model, &self.composition, &self.text, &self.read),
            };
            let Form::Program(program) = read else {
                return Err(Refusal::Composition("the binding is not a program read"));
            };
            let mut s = composition
                .session(model, Policy::Threshold, n + 1)
                .map_err(session)?;
            for id in text.ids(&words[..i]).map_err(session)? {
                s.push_unscored_from(id, qlm_wgraph::Mode::Observed)
                    .map_err(session)?;
            }
            loop {
                if cancel() {
                    return Err(Refusal::Cancelled);
                }
                if out.len() >= limit {
                    return Err(Refusal::Limit("positions"));
                }
                let row = s.occurrence_input().map_err(session)?;
                let known = words.get(i).map(|w| text.id(w));
                let target = match known {
                    None => text.end(),
                    Some(Some(id)) => id,
                    Some(None) => text
                        .id(RESIDUAL)
                        .ok_or(Refusal::Composition("no residual row"))?,
                };
                let g = s.document().graph();
                let decisions = (program.decisions(&g, &mut |_, _| Ok(())))
                    .map_err(|e| session(e.to_string()))?;
                drop(g);
                out.push(Position {
                    base: row[target as usize].exp(),
                    members: (decisions.iter())
                        .map(|d| d.outcome.decided().map(|w| w == target))
                        .collect(),
                });
                if i == n {
                    return Ok(());
                }
                i += 1;
                if known != Some(Some(target)) {
                    break; // a new word: bind again with it
                }
                s.push_unscored_from(target, qlm_wgraph::Mode::Observed)
                    .map_err(session)?;
            }
        }
    }

    /// Fit the weights on `fit` and score them on the disjoint `check` documents, with the read off as the control.
    pub fn fit(
        &self,
        fit: &[String],
        check: &[String],
        limits: Limits,
        cancel: &dyn Fn() -> bool,
        report: &dyn Fn(Progress),
    ) -> Result<Fitted<'_>> {
        limits.validate()?;
        let seen: BTreeSet<&String> = fit.iter().collect();
        if let Some(i) = check.iter().position(|d| seen.contains(d)) {
            return Err(Refusal::Overlap(i));
        }
        let train = self.observe(fit, limits.positions, cancel, report)?;
        let members = self.read().members();
        let estimate = em(&train, members, &limits, cancel, report)?;
        let left = limits.positions - train.len();
        let held = self.observe(check, left, cancel, report)?;
        let [fit_score, check_score] = [&train, &held].map(|p| score(p, &estimate.weights));
        let all = [fit_score, check_score];
        if !all
            .iter()
            .all(|s| s.log_likelihood.is_finite() && s.control.is_finite())
        {
            return Err(Refusal::NonFinite);
        }
        let declared = self
            .read()
            .policy()
            .ok_or(Refusal::Composition("no policy"))?;
        let read = Program::new(Declared {
            weights: estimate.weights.clone(),
            ..declared
        })
        .map_err(|e| Refusal::Session(e.to_string()))?;
        Ok(Fitted {
            parent: self,
            read,
            estimate,
            fit: fit_score,
            check: check_score,
            documents: [sha256_strings(fit), sha256_strings(check)],
            limits,
        })
    }
}

/// The sha256 of documents, as one JSON array of strings.
fn sha256_strings(docs: &[String]) -> String {
    sha256_hex(
        serde_json::to_string(docs)
            .expect("strings serialise")
            .as_bytes(),
    )
}

fn score(positions: &[Position], weights: &Weights) -> Score {
    Score {
        positions: positions.len(),
        decided: (positions.iter())
            .filter(|p| p.members.iter().any(Option::is_some))
            .count(),
        log_likelihood: log_likelihood(positions, weights),
        control: positions.iter().map(|p| p.base.ln()).sum(),
    }
}

/// A fitted read and its parent, not yet saved.
pub struct Fitted<'a> {
    parent: &'a Parent,
    pub read: Program,
    pub estimate: Estimate,
    pub fit: Score,
    pub check: Score,
    /// The sha256 of the fit and of the check documents.
    pub documents: [String; 2],
    limits: Limits,
}

impl Fitted<'_> {
    /// What the section's provenance records of the fit.
    pub fn record(&self) -> Value {
        let [fit, check] = &self.documents;
        super::base::decimals(
            json!({"writer": WRITER, "parent": self.parent.checkpoint.id,
            "sources": [{"path": "fit documents", "sha256": fit}, {"path": "check documents", "sha256": check}],
            "members": "supplied", "weights": "fitted", "limits": self.limits,
            "fit": {"criterion": self.estimate.criterion, "iterations": self.estimate.iterations,
                "log_likelihood": {"fit": self.fit.log_likelihood, "check": self.check.log_likelihood},
                "control": {"fit": self.fit.control, "check": self.check.control},
                "positions": {"fit": self.fit.positions, "check": self.check.positions}}}),
        )
    }

    /// Write the parent's model and sections with the fitted read in place of its own, and return the new checkpoint's
    /// id.
    pub fn save(&self, out: &Path, engine: String, created: &str) -> Result<String> {
        let Parent {
            checkpoint,
            sections,
            ..
        } = self.parent;
        let recorded = |keys: &[&str]| {
            let mut v = checkpoint.manifest.get("provenance");
            for k in keys {
                v = v.and_then(|v| v.get(k));
            }
            v.cloned()
        };
        let native = Refusal::Composition("it is not a native checkpoint");
        let (Some(Value::Object(old)), Some(population), Some(policies), Some(_)) = (
            recorded(&["sections"]),
            recorded(&["hashes", HASH_POPULATION]),
            checkpoint.config(POLICIES).cloned(),
            recorded(&[MODEL_PROVENANCE]),
        ) else {
            return Err(native);
        };
        let mut provenance: BTreeMap<String, Value> = old.into_iter().collect();
        provenance.insert(crate::occurrence::NAME.into(), self.record());
        let mut joint = sections.clone();
        joint.occurrences = Some(self.read.clone().into());
        let model = NativeModel::of_checkpoint(checkpoint, sections)?;
        let seen = json!([population, self.documents]);
        let hashes = NativeHashes {
            engine,
            population: sha256_hex(seen.to_string().as_bytes()),
        };
        Ok(write_native(
            &model,
            &joint,
            policies,
            &provenance,
            &[],
            &hashes,
            crate::sections::EntryPoint::ProgramExample,
            out,
            created,
        )?)
    }
}

#[cfg(test)]
#[path = "programs_tests.rs"]
mod tests;
