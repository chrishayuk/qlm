//! The slot memory run along a document, token by token, and composed with a model's
//! next-token distribution.
//!
//! The document is a sequence of spans ended by an end token (sentences ended by END). The
//! caller pushes every token with the current span's focus (the keys it addresses), and after
//! each end token commits the span: the subject to write (or none), whether the span writes at
//! all (e.g. questions assert nothing), and the focus to carry into the next span. Those are
//! the caller's decisions; the session keeps the clock, the store, the context key, the focus
//! carry, the values consumed in the current span and the key of the last read.
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS.next_log_probs`, `push_unscored`, `_commit`).

use super::read::{Key, ReadTables};
use super::{SlotConfig, SlotMemory};
use crate::cycle::construct::IdentityPolicy;
use crate::cycle::selection::{normalise_log, Reduction};
use qlm_wgraph::StateBudgets;
use std::sync::Arc;

/// A document's slot memory and read state.
#[derive(Clone, Debug)]
pub struct SlotSession {
    cfg: SlotConfig,
    tables: Option<Arc<ReadTables>>,
    end: u32,
    max_tokens: usize,
    mem: SlotMemory,
    pushed: usize,
    recent: Vec<u32>,
    span: Vec<u32>,
    used: Vec<u32>,
    carry_focus: Vec<u32>,
    read_key: Option<Key>,
    awaiting_commit: bool,
}

impl SlotSession {
    /// A session over at most `max_tokens` tokens, each mention's referent constructed under `identity` (declared;
    /// an invalid policy is refused), each slot keeping at most `max_versions` live versions (declared;
    /// 0 is refused); `tables` enable the learned read ([`SlotSession::next_log_probs`]); without them only
    /// [`SlotSession::boost`] reads.
    pub fn new(
        cfg: SlotConfig,
        tables: Option<ReadTables>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        Self::shared(
            cfg,
            tables.map(Arc::new),
            end,
            max_tokens,
            (max_versions, identity),
        )
    }

    /// As [`SlotSession::new`], reading tables shared with other sessions.
    pub fn shared(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        if let Some(t) = &tables {
            t.check()?;
        }
        Self::with_checked_tables(cfg, tables, end, max_tokens, (max_versions, identity))
    }

    /// As [`SlotSession::shared`], for tables the caller has already checked
    /// ([`ReadTables::check`] walks every key: a composition checks its tables once, not per
    /// session).
    pub fn with_checked_tables(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
    ) -> Result<Self, String> {
        // Entities: at most every pushed token and every committed subject. Versions: at most two slot writes per
        // pushed token (its value and its reverse link), each one version node, retired ones included. Edges per
        // node: one slot per class on a holder, and a version's holder, value, predecessor and retirement.
        let budgets = StateBudgets {
            max_nodes: max_tokens.saturating_mul(4).saturating_add(1),
            max_edges: (cfg.slot_of.iter().max().map_or(1, |&c| c as usize + 1))
                .max(super::VERSION_EDGES),
            max_dense_values: 0,
        };
        Self::on_graph(
            cfg,
            tables,
            end,
            max_tokens,
            (max_versions, identity),
            qlm_wgraph::shared_graph(budgets),
        )
    }

    /// As [`SlotSession::with_checked_tables`], with the memory in the working graph `g` (a
    /// document's, shared with its other mechanisms; its budgets bound the memory's writes).
    pub fn on_graph(
        cfg: SlotConfig,
        tables: Option<Arc<ReadTables>>,
        end: u32,
        max_tokens: usize,
        (max_versions, identity): (u32, IdentityPolicy),
        g: qlm_wgraph::SharedGraph,
    ) -> Result<Self, String> {
        cfg.check()?;
        identity.check().map_err(|e| e.to_string())?;
        if max_versions == 0 {
            return Err(super::SlotWriteError::Bound { limit: 0 }.to_string());
        }
        if end as usize >= cfg.slot_of.len() {
            return Err(format!("end token {end} outside the vocabulary"));
        }
        let declared = cfg.declared();
        Ok(SlotSession {
            cfg,
            tables,
            end,
            max_tokens,
            mem: SlotMemory::on(g, max_versions, identity, declared),
            pushed: 0,
            recent: Vec::new(),
            span: Vec::new(),
            used: Vec::new(),
            carry_focus: Vec::new(),
            read_key: None,
            awaiting_commit: false,
        })
    }

    pub fn memory(&self) -> &SlotMemory {
        &self.mem
    }
    pub fn config(&self) -> &SlotConfig {
        &self.cfg
    }
    /// The end token (closes a span).
    pub fn end(&self) -> u32 {
        self.end
    }
    pub fn tables(&self) -> Option<&ReadTables> {
        self.tables.as_deref()
    }
    /// Tokens of the current span.
    pub fn span(&self) -> &[u32] {
        &self.span
    }
    /// The key of the last pushed token's read, if it was a value read from the memory.
    pub fn read_key(&self) -> Option<&Key> {
        self.read_key.as_ref()
    }
    pub fn awaiting_commit(&self) -> bool {
        self.awaiting_commit
    }

    /// The focus in effect: the current span's, or (with carry) the previous span's when the
    /// current one has none.
    pub fn focus(&self, current: &[u32]) -> Vec<u32> {
        if current.is_empty() {
            self.carry_focus.clone()
        } else {
            current.to_vec()
        }
    }

    /// The memory's read weights for the current span's focus.
    pub fn weights(&self, focus: &[u32]) -> Vec<(u32, f64)> {
        let exclude: &[u32] = if self.cfg.consume { &self.used } else { &[] };
        self.mem.weights(&self.focus(focus), &self.cfg, exclude)
    }

    fn key(&self) -> Option<Key> {
        self.tables.as_ref().map(|t| t.key(&self.recent))
    }

    fn ready(&self) -> Result<(), String> {
        if self.awaiting_commit {
            Err("the span has ended: commit it first".into())
        } else {
            Ok(())
        }
    }

    /// The learned read of `lp` (needs tables): the mixture with the memory's values at the
    /// current key and condition `cond`, then the post-read continuation if the last token was
    /// a value read.
    pub fn next_log_probs(
        &self,
        lp: &[f64],
        focus: &[u32],
        cond: Option<u32>,
    ) -> Result<Vec<f64>, String> {
        self.ready()?;
        let t = self
            .tables
            .as_ref()
            .ok_or("the learned read needs tables; use boost")?;
        let key = t.key(&self.recent);
        let wt = self.weights(focus);
        let out = if wt.is_empty() {
            lp.to_vec()
        } else {
            t.mix(lp, &wt, &self.cfg.slot_of, &key, cond)
                .map_err(|e| e.to_string())?
        };
        Ok(match &self.read_key {
            Some(k) => t.post(&out, k).map_err(|e| e.to_string())?,
            None => out,
        })
    }

    /// The fixed-strength read: lp + gamma · weight, renormalised (unchanged with no weights).
    pub fn boost(&self, lp: &[f64], focus: &[u32], gamma: f64) -> Result<Vec<f64>, String> {
        self.ready()?;
        if !gamma.is_finite() {
            return Err(format!("gamma {gamma} must be finite"));
        }
        let wt = self.weights(focus);
        if wt.is_empty() || gamma == 0.0 {
            return Ok(lp.to_vec());
        }
        let mut out = lp.to_vec();
        let terms = wt
            .into_iter()
            .map(|(v, w)| (v as usize, gamma * w))
            .filter(|(i, _)| *i < lp.len());
        Reduction::LogScore
            .accumulate(&mut out, terms, |_, _| {})
            .expect("only in-vocabulary weights");
        normalise_log(&mut out);
        Ok(out)
    }

    /// Push a token, with the focus in effect before it. With tables, a token that was one of
    /// the memory's values records its read key (and, with consume, is not read again in this
    /// span). After the end token, [`SlotSession::commit`] must follow.
    pub fn push(&mut self, tok: u32, focus: &[u32]) -> Result<(), String> {
        self.ready()?;
        if tok as usize >= self.cfg.slot_of.len() {
            return Err(format!("token {tok} outside the vocabulary"));
        }
        if self.pushed >= self.max_tokens {
            return Err(format!(
                "the session is limited to {} tokens",
                self.max_tokens
            ));
        }
        if let Some(key) = self.key() {
            let hit = self.weights(focus).iter().any(|&(v, _)| v == tok);
            self.read_key = hit.then_some(key);
            if hit {
                self.used.push(tok);
            }
        }
        self.pushed += 1;
        if let Some(t) = &self.tables {
            self.recent.push(tok);
            if self.recent.len() > t.context {
                self.recent.remove(0);
            }
        }
        if tok == self.end {
            self.awaiting_commit = true;
        } else {
            self.span.push(tok);
        }
        Ok(())
    }

    /// Close the span after its end token: if `write`, the span is not empty and there is a
    /// subject, one transition writes it (see [`SlotMemory::commit`]); `carry_focus` becomes
    /// the focus carried into the next span (with carry on). Consumed values are released.
    pub fn commit(
        &mut self,
        subject: Option<u32>,
        write: bool,
        carry_focus: &[u32],
    ) -> Result<(), String> {
        if !self.awaiting_commit {
            return Err("commit follows an end token".into());
        }
        let span = std::mem::take(&mut self.span);
        self.used.clear();
        self.carry_focus = if self.cfg.carry {
            carry_focus.to_vec()
        } else {
            Vec::new()
        };
        self.awaiting_commit = false;
        match subject {
            Some(s) if write && !span.is_empty() => {
                self.mem.commit(s, &span, &self.cfg).map_err(String::from)
            }
            _ => Ok(()),
        }
    }
}
