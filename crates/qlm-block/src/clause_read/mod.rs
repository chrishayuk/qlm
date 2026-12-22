//! **The clause read**: which earlier clause the current sentence is about, and which of its words comes next.
//! EXPERIMENT (21 Dec 2026): off in every delivered model. An absent section leaves every prediction bit for bit.
//!
//! Two steps.
//! 1. Each clause of the earlier sentences gets a log score from the words it shares with the current sentence and from
//!    its place ([`Evidence`]); the scores make `p(clause)`.
//! 2. The used words that exactly one earlier clause holds are the read's members. Their total in the row it is given
//!    stays as it is, and is shared out in proportion to `row(w) · p(clause of w)^weight`.
//!
//! It redistributes only: it cannot raise what the used words get together. Every other outcome (END, the unknown row,
//! new words, words that several clauses hold, words of the current sentence alone) keeps the row's value bit for bit;
//! the members' total is kept to the rounding of one sum. The row may be the native model's or that of the
//! occurrence read: neither is known here.
//!
//! Clauses, their words and the shared words are read from the graph through the lexical identity edge at every
//! prediction ([`clauses`]), so an edit of that edge changes the evidence and its undo gives it back. The words that
//! cut a clause are supplied model data ([`Cuts`]).
mod clauses;
mod evidence;
mod write;
pub(crate) use write::{invalidate, INTERVENTION};

pub use clauses::{own_clause, Clause, Member, Place, Reading, Shared};
pub use evidence::Evidence;
pub use write::{share_out, CUTS_SUPPLIED, MEMBER, READ_MADE, SELECTS};

use crate::lexical::detached_form;
use crate::compose::StepAllowance;
use crate::cycle::selection::Reduction;
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::{form_of, Rows, Unresolved};
use crate::occurrence::reuse::{declared, terms, total, Weighted};
use crate::occurrence::ReadError;
use qlm_program::capability::Id;
use qlm_wgraph::policies::ReadAddress;
use qlm_wgraph::{basics::NodeId, Address, Graph, StateError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub const NAME: &str = "clause_read";
/// The section's format (`config.requires`), unchanged since the read was first fitted.
pub const FEATURE: &str = "clause-read/1";
/// Version 2 of the read's semantics (21 Dec 2026): it writes its clauses and its choice on the graph and leaves the
/// distribution as it is. A section records it (`semantics`); one that does not was fitted under version 1, which
/// shared the words out itself, and is refused.
pub const SEMANTICS: &str = "clause-read/2";
pub const VERSION: u32 = 1;

/// Values held for one Token besides its clause's evidence: its clause, word, form and use.
const PER_TOKEN: u64 = 8;
/// Nodes read for one Token: itself, its form twice (as a member and as a cut), and once as a shared word's use.
const NODES_PER_TOKEN: u64 = 4;

/// Where a piece of knowledge came from. Learning it is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Supplied,
}

/// The words that start a new clause inside a sentence. Each belongs to the clause it starts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuts {
    pub words: Vec<String>,
    /// Their vocabulary rows, in the same order.
    pub rows: Vec<u32>,
    pub origin: Origin,
}

/// The second step's one type of evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The log probability of the word's clause.
    ClauseLogp,
}

/// What the read knows of each vocabulary row (checkpoint arrays).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Data {
    /// The words that can link two clauses.
    pub links: Vec<bool>,
    /// The words that count as common.
    pub common: Vec<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClauseRead {
    pub version: u32,
    /// The semantics the read was fitted under: [`SEMANTICS`]. A section without it was fitted under clause-read/1,
    /// which shared the words out itself, and is refused at load (`NativeRefusal::FittedUnder`), never run as a writer.
    pub semantics: String,
    pub text: String,
    pub width: usize,
    pub unknown: Option<u32>,
    pub max_tokens: usize,
    pub cuts: Cuts,
    /// Step 1: which clause.
    pub clause: Vec<Weighted<Evidence>>,
    /// Step 2: which word.
    pub word: Weighted<Source>,
    #[serde(skip)]
    pub data: Arc<Data>,
    /// The outcome each form names: a cache of the frozen model, built through the resolver when the sections are
    /// loaded ([`crate::sections::Sections::attach_rows`]).
    #[serde(skip)]
    pub rows: Arc<Rows>,
}

impl ClauseRead {
    /// The policy a section's config states, without its arrays.
    pub(crate) fn header(value: &Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        // one spelling of each policy: a hashed manifest has no second form
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        let vocab = self.width.saturating_sub(1);
        let rows = &self.cuts.rows;
        let distinct: std::collections::BTreeSet<_> = rows.iter().collect();
        if self.version != VERSION
            || self.semantics != SEMANTICS
            || self.text != crate::spell::SENTENCES_1
            || self.width < 3
            || self.width > u32::MAX as usize
            || self.max_tokens == 0
            || !declared(&self.clause)
            || !declared(std::slice::from_ref(&self.word))
            || self.unknown.is_some_and(|u| u as usize >= vocab)
        {
            return Err("invalid clause policy or limits".into());
        }
        if rows.len() != self.cuts.words.len()
            || distinct.len() != rows.len()
            || (rows.iter()).any(|&r| r as usize >= vocab || Some(r) == self.unknown)
        {
            return Err("invalid clause cuts".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        let v = width.saturating_sub(1);
        if width != self.width {
            return Err("invalid clause read width".into());
        }
        if self.data.links.len() != v || self.data.common.len() != v {
            return Err("invalid clause read word tables".into());
        }
        Ok(())
    }

    pub(crate) fn check_vocab(&self, vocab: &[String]) -> Result<(), ReadError> {
        self.check(vocab.len() + 1)?;
        if crate::spell::unknown_row(vocab) != self.unknown {
            return Err("the clause policy names another unknown word".into());
        }
        let cuts = self.cuts.rows.iter().zip(&self.cuts.words);
        if cuts.clone().any(|(&r, w)| vocab[r as usize] != *w) {
            return Err("a clause cut names another word".into());
        }
        Ok(())
    }

    fn held_per_token(&self) -> u64 {
        PER_TOKEN + self.clause.len() as u64
    }

    /// What a session needs beside `base`, the allowance of its other reads.
    pub fn allowance(&self, base: StepAllowance) -> StepAllowance {
        StepAllowance {
            // at most one Clause node per Token, which reads that count the graph's nodes see
            nodes_per_token: base.nodes_per_token.max(NODES_PER_TOKEN) + 1,
            held_per_token: base.held_per_token.max(self.held_per_token()),
            ..base
        }
    }

    /// Every occurrence of a word that has, or had, an identity edge: the Token, its form, and whether it is attached.
    pub fn identities(&self, g: &Graph) -> Result<Vec<(NodeId, NodeId, bool)>, ReadError> {
        let end = self.width - 1;
        let mut out = vec![];
        for n in g.token_sequence().map_err(ReadError::Graph)? {
            if g.token(n).and_then(|t| usize::try_from(t).ok()) == Some(end) {
                continue;
            }
            match form_of(g, n) {
                Ok(form) => out.push((n, form, true)),
                Err(Unresolved::NoForm(_)) => {
                    out.extend(detached_form(g, n).map(|form| (n, form, false)))
                }
                Err(e) => return Err(ReadError::Identity(e)),
            }
        }
        Ok(out)
    }

    /// The log probability of each clause (step 1).
    pub fn choose(&self, found: &Reading) -> Result<Vec<f64>, ReadError> {
        let scores = found.values.iter().map(|v| total(&self.clause, v));
        Reduction::LogScore
            .apply(scores.collect(), [], None)
            .ok_or(ReadError::Invalid("the clause scores leave no mass"))
    }

    /// The row clause-read/1 made of `base` (its step 2), given the clauses' log probabilities: kept for that
    /// version's parity tests only. Inference no longer applies it: the selected read ([`crate::selected_read`])
    /// shares the words out from the edges this read writes. Both share through [`share_out`].
    #[cfg(test)]
    fn share(&self, base: &[f64], found: &Reading, logp: &[f64]) -> Result<Vec<f64>, ReadError> {
        let score = self.word.weight / self.word.scale;
        let members: Vec<(usize, f64)> = (found.members.iter())
            .map(|m| (m.word as usize, score * logp[m.clause]))
            .collect();
        share_out(base, &members)
    }

    /// The row clause-read/1's step 2 makes of `base` from what it found (its fit and report; see [`Self::share`]).
    #[cfg(test)]
    pub fn combine(&self, base: &[f64], found: &Reading) -> Result<Vec<f64>, ReadError> {
        if base.len() != self.width {
            return Err("clause read row width".into());
        }
        match found.clauses.is_empty() {
            true => Ok(base.to_vec()),
            false => self.share(base, found, &self.choose(found)?),
        }
    }

    #[cfg(test)]
    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        self.combine(base, &self.read(g)?)
    }

    /// The row, each clause with its Tokens, evidence and probability, the shared words with their witnesses, and
    /// the words that were shared out.
    pub(crate) fn evidence(&self, g: &Graph, base: &[f64]) -> Result<(Vec<f64>, Value), ReadError> {
        let found = self.read(g)?;
        let row = base.to_vec(); // The clause stage writes edges only.
        if found.clauses.is_empty() {
            return Ok((
                row,
                json!({"form": NAME, "clauses": [],"selection":write::live(g)?}),
            ));
        }
        let logp = self.choose(&found)?;
        let clause = |(i, c): (usize, &Clause)| {
            json!({"tokens": c.tokens, "proposed_log_prob": logp[i], "score": total(&self.clause, &found.values[i]),
                "terms": terms(&self.clause, &found.values[i])})
        };
        let clauses: Vec<Value> = found.clauses.iter().enumerate().map(clause).collect();
        let shared: Vec<Value> = (found.shared.iter())
            .map(|s| json!({"word": s.word, "form": s.form, "witnesses": s.witnesses}))
            .collect();
        let members: Vec<Value> = (found.members.iter())
            .map(|m| json!({"word": m.word, "form": m.form, "clause": m.clause, "witnesses": m.witnesses}))
            .collect();
        let report = json!({"form": NAME, "clauses": clauses,"selection":write::live(g)?, "shared": shared, "members": members});
        Ok((row, report))
    }
}

/// Step 1 as an address: each earlier clause, named by its first Token, with its score.
impl ReadAddress for ClauseRead {
    fn scores(&self, g: &Graph, _from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        let found = (self.read(g)).map_err(|_| StateError::Malformed("clause read"))?;
        let scored = (found.clauses.iter().zip(&found.values))
            .map(|(c, v)| (c.start(), total(&self.clause, v)))
            .collect();
        Ok(qlm_wgraph::address::sorted(scored))
    }
}
impl Address for ClauseRead {
    fn address(&self, g: &mut Graph, from: NodeId) -> Result<Vec<(NodeId, f64)>, StateError> {
        self.scores(g, from)
    }
}

impl Operator for ClauseRead {
    fn content(&self) -> Id {
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(&(SEMANTICS, self)).expect("a plain policy serialises"));
        for table in [&self.data.links, &self.data.common] {
            table.iter().for_each(|&b| h.update([u8::from(b)]));
        }
        Id::from_bytes(h.finalize().into())
    }
    /// The distribution is not changed: what this read found is written at the word start ([`Operator::read`]).
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        Ok(Output {
            row: row.to_vec(),
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn reads_word_start(&self) -> bool {
        true
    }
    fn read(&self, g: &mut Graph, _: &mut crate::compose::StepReads<'_>) -> Result<bool, String> {
        self.write_selection(g)
    }
    fn derived_types(&self) -> Vec<String> {
        write::DERIVED.iter().map(|s| s.to_string()).collect()
    }
    fn work(&self) -> u64 {
        (self.max_tokens * (1 + self.clause.len()) + self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: NODES_PER_TOKEN * n,
            held: n * self.held_per_token() + 2 * self.width as u64,
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
