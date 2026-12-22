//! **The selected read**: which word of the clauses another read selected comes next.
//! EXPERIMENT (21 Dec 2026): off in every delivered model. An absent section leaves every prediction bit for bit.
//!
//! It reads only what is on the graph. From the last Token it follows the weighted edges named by [`SelectedRead::selects`]
//! to the selected nodes, and from each the edges named by [`SelectedRead::members`] to its Tokens, through the shared
//! [`WeightedPath`] policy. The relation names are model data: any writer of such edges is read the same way. Today
//! the clause read writes them ([`crate::clause_read`]).
//!
//! Count each word once per selected node. A word shared by several alternatives has no unique
//! witness and stays outside the redistribution, as does the unknown row. Each eligible word
//! receives the weight of its unique node. The graph retains the individual token occurrences.
mod condition;
mod contribution;
mod slot_fit;
use crate::cycle::selection::share_out;
use crate::cycle::{Operator, Output, Physical};
use crate::lexical::{form_of, Rows, Unresolved};
use crate::occurrence::reuse::{declared, Weighted};
use crate::occurrence::ReadError;
pub use condition::{
    needs_slots, predicates_valid, strengths_valid, strongest, Conditions, Predicate, Real,
    MAX_PREDICATES,
};
pub use contribution::{Contribution, Evidence, Fitted, Form};
use qlm_program::capability::Id;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::path::WeightedPath;
use qlm_wgraph::policies::ReadAddress;
use qlm_wgraph::Graph;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
pub use slot_fit::{SlotRefusal, SlotTable, EMBEDDING};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const NAME: &str = "selected_read";
pub const FEATURE: &str = "selected-read/1";
pub const VERSION: u32 = 1;

/// Nodes read for one Token: a member Token and its form, at most once per selected node.
const NODES_PER_TOKEN: u64 = 2;

/// The read's one type of evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The log of an eligible word's selection weight.
    SelectionLogWeight,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedRead {
    pub version: u32,
    pub width: usize,
    pub unknown: Option<u32>,
    pub max_tokens: usize,
    /// The weighted relations from the last Token to the selected nodes, in order.
    pub selects: Vec<String>,
    /// The relations from a selected node to its Tokens, in order.
    pub members: Vec<String>,
    /// β: how sharply the selection weight shares out the words' total.
    pub word: Weighted<Source>,
    /// Omit to preserve the original redistribution-only checkpoint exactly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contribution: Option<Contribution>,
    /// The outcome each form names (from the width alone).
    #[serde(skip)]
    pub rows: Arc<Rows>,
    /// The slot fit of each outcome, from the model's own embedding: attached at load when a predicate needs it.
    #[serde(skip)]
    pub slots: Option<Arc<SlotTable>>,
}

impl SelectedRead {
    /// The policy a section's config states.
    pub(crate) fn header(value: &serde_json::Value) -> Option<Self> {
        let read: Self = serde_json::from_value(value.clone()).ok()?;
        (serde_json::to_value(&read).ok()? == *value && read.check_policy().is_ok()).then_some(read)
    }

    fn check_policy(&self) -> Result<(), ReadError> {
        let vocab = self.width.saturating_sub(1);
        if self.contribution.as_ref().is_some_and(|c| !c.valid())
            || self
                .selects
                .iter()
                .chain(&self.members)
                .any(|s| s.is_empty())
            || self.version != VERSION
            || self.width < 3
            || self.width > u32::MAX as usize
            || self.max_tokens == 0
            || self.selects.is_empty()
            || self.members.is_empty()
            || !declared(std::slice::from_ref(&self.word))
            || !self.word.weight.is_finite()
            || !(self.word.scale.is_finite() && self.word.scale > 0.0)
            || self.unknown.is_some_and(|u| u as usize >= vocab)
        {
            return Err("invalid selected read policy or limits".into());
        }
        Ok(())
    }

    pub fn check(&self, width: usize) -> Result<(), ReadError> {
        self.check_policy()?;
        if width != self.width {
            return Err("invalid selected read width".into());
        }
        Ok(())
    }

    fn word_of(&self, g: &Graph, token: NodeId) -> Result<Option<u32>, ReadError> {
        match form_of(g, token) {
            Ok(form) => {
                let rows = (self.rows.checked(self.width))
                    .ok_or("the selected read has no row index of its composition")?;
                Ok(rows.row(g, form))
            }
            Err(Unresolved::NoForm(_)) => Ok(None),
            Err(e) => Err(ReadError::Identity(e)),
        }
    }

    /// Each word that exactly one of the selected nodes holds (through the member relations), with the weight of the
    /// selects edge to that node, in word order; empty when nothing is selected. A word several selected nodes hold is
    /// no evidence of one, so it is left to the row; so is every word no selected node holds. The unknown row is no
    /// word, so it is left out. The read names no kind of node: what the edges reach is what it reads.
    pub fn found(&self, g: &Graph) -> Result<Vec<(u32, f64)>, ReadError> {
        let Some(&last) = g.token_sequence().map_err(ReadError::Graph)?.last() else {
            return Ok(vec![]);
        };
        if g.token_nodes().len() > self.max_tokens {
            return Err(ReadError::TokenLimit);
        }
        let selects = WeightedPath {
            relations: self.selects.clone(),
        };
        let members = WeightedPath {
            relations: self.members.clone(),
        };
        let mut held: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (node, w) in selects.scores(g, last).map_err(ReadError::Graph)? {
            let mut words = BTreeSet::new();
            for (t, _) in members.scores(g, node).map_err(ReadError::Graph)? {
                words.extend(self.word_of(g, t)?);
            }
            for word in words {
                held.entry(word).or_default().push(w);
            }
        }
        Ok((held.into_iter())
            .filter(|(word, by)| by.len() == 1 && Some(*word) != self.unknown)
            .map(|(word, by)| (word, by[0]))
            .collect())
    }

    /// The row after the redistribution, with the eligible words (id, weight) it used: what the contribution and its
    /// conditions read. Report-only callers see exactly what inference computes.
    pub fn observe(
        &self,
        g: &Graph,
        base: &[f64],
    ) -> Result<(Vec<f64>, Vec<(u32, f64)>), ReadError> {
        if base.len() != self.width {
            return Err("selected read row width".into());
        }
        let found = self.found(g)?;
        let beta = self.word.weight / self.word.scale;
        let members: Vec<(usize, f64)> = (found.iter().copied())
            .map(|(word, w)| (word as usize, beta * w.ln()))
            .collect();
        Ok((
            share_out(base, &members).map_err(ReadError::Selection)?,
            found,
        ))
    }

    /// Redistribute eligible mass, then apply the optional global contribution.
    pub fn predict(&self, g: &Graph, base: &[f64]) -> Result<Vec<f64>, ReadError> {
        self.predict_observed(g, base, |_, _| {})
    }
    pub(crate) fn predict_observed(
        &self,
        g: &Graph,
        base: &[f64],
        observe: impl FnOnce(&[(u32, f64)], Option<f64>),
    ) -> Result<Vec<f64>, ReadError> {
        if base.len() != self.width {
            return Err("selected read row width".into());
        }
        let (mixed, found) = self.observe(g, base)?;
        if let Some(policy) = &self.contribution {
            let resolved = self.resolve(g, &mixed, &found, policy)?;
            observe(&found, Some(resolved.weight));
            resolved.settle(&mixed, &found)
        } else {
            observe(&found, None);
            Ok(mixed)
        }
    }
}

impl Operator for SelectedRead {
    fn content(&self) -> Id {
        let mut h = Sha256::new();
        h.update(serde_json::to_vec(&(FEATURE, self)).expect("a plain policy serialises"));
        Id::from_bytes(h.finalize().into())
    }
    fn apply(&self, g: &Graph, _: NodeId, _: NodeId, row: &[f64]) -> Result<Output, String> {
        Ok(Output {
            row: self.predict(g, row).map_err(|e| format!("{e:?}"))?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn work(&self) -> u64 {
        (self.max_tokens + self.width) as u64
    }
    fn physical(&self, g: &Graph) -> Physical {
        let n = g.token_nodes().len() as u64;
        Physical {
            nodes_read: NODES_PER_TOKEN * n,
            held: n + 2 * self.width as u64,
        }
    }
}
// Its tests are with the clause read's, which writes the edges it reads (`clause_read/tests.rs`).
