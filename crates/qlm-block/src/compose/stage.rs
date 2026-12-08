//! The stage interface and the stages over the base vocabulary.
//!
//! A [`ComposeStage`] transforms the next-token log-probabilities over the base vocabulary at the
//! current position and observes every base token pushed. A pushed token carries its spelling
//! when it stands for a spelled word (the open vocabulary pushes the base's unknown token at the
//! word's end), so a stage that needs the word stream reads the assembled word there.

use super::config::{ExactMixConfig, SlotStageConfig};
use super::document::Document;
use super::rules::SlotRules;
use crate::exact::ExactMemory;
use crate::mix;
use crate::slots::{ReadTables, SlotConfig, SlotMemory, SlotSession};
use std::sync::Arc;

/// A base token pushed to the stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pushed<'a> {
    pub token: u32,
    /// The spelled word the token stands for (the open vocabulary's unknown token), if any.
    pub spelling: Option<&'a str>,
}

/// One stage of a composed session, over the base vocabulary.
pub trait ComposeStage {
    /// The stage's kind (its configuration's `kind`).
    fn kind(&self) -> &'static str;
    /// The distribution at the current position, given the one below the stage and the document.
    fn apply(&self, doc: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String>;
    /// Observe a pushed base token (already appended to `doc`).
    fn push(&mut self, doc: &Document, tok: &Pushed<'_>) -> Result<(), String>;
    /// The stage's slot memory, if it keeps one (read by stages above the open vocabulary).
    fn slot_memory(&self) -> Option<&SlotMemory> {
        None
    }
}

/// The exact-context memory, mixed log-linearly ([`crate::mix::log_linear`]) with the
/// distribution below. It reads the last `order - 1` tokens of the configured prefix followed by
/// the document's tokens.
pub struct ExactStage {
    mem: Arc<ExactMemory>,
    cfg: ExactMixConfig,
}

impl ExactStage {
    pub fn new(mem: Arc<ExactMemory>, cfg: ExactMixConfig) -> Result<Self, String> {
        if let Some(&t) = cfg.prefix.iter().find(|&&t| t as usize >= mem.vocab()) {
            return Err(format!("prefix token {t} outside the memory's vocabulary"));
        }
        Ok(ExactStage { mem, cfg })
    }

    /// The context the memory reads in `doc`: the last `order - 1` tokens of prefix + document.
    pub fn context(&self, doc: &Document) -> Vec<u32> {
        let keep = self.mem.config().order.saturating_sub(1);
        let d = doc.tokens();
        let from_doc = d.len().min(keep);
        let from_prefix = (keep - from_doc).min(self.cfg.prefix.len());
        let mut c = self.cfg.prefix[self.cfg.prefix.len() - from_prefix..].to_vec();
        c.extend_from_slice(&d[d.len() - from_doc..]);
        c
    }
}

impl ComposeStage for ExactStage {
    fn kind(&self) -> &'static str {
        "exact_log_linear"
    }
    fn apply(&self, doc: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        let p = self.mem.dist(&self.context(doc))?;
        mix::log_linear(&lp, &p, self.cfg.k_base, self.cfg.w, self.cfg.floor)
    }
    fn push(&mut self, _: &Document, tok: &Pushed<'_>) -> Result<(), String> {
        if tok.token as usize >= self.mem.vocab() {
            return Err(format!("token {} outside the memory", tok.token));
        }
        Ok(())
    }
}

/// The slot memory with its learned read, driven by the decision rules ([`SlotRules`]).
pub struct SlotStage {
    session: SlotSession,
    rules: SlotRules,
    end: u32,
    /// The most recent subject written.
    last: Option<u32>,
    /// The condition set by the previous span.
    cond: Option<u32>,
}

impl SlotStage {
    pub fn new(
        slots: SlotConfig,
        tables: Arc<ReadTables>,
        cfg: &SlotStageConfig,
        end: u32,
        max_tokens: usize,
    ) -> Result<Self, String> {
        tables.check()?;
        Self::with_checked_tables(slots, tables, cfg, end, max_tokens)
    }

    /// As [`SlotStage::new`], for tables already checked (a composition checks its tables once).
    pub(crate) fn with_checked_tables(
        slots: SlotConfig,
        tables: Arc<ReadTables>,
        cfg: &SlotStageConfig,
        end: u32,
        max_tokens: usize,
    ) -> Result<Self, String> {
        let budgets = qlm_wgraph::StateBudgets {
            max_nodes: max_tokens.saturating_mul(2).saturating_add(1),
            max_edges: slots.slot_of.iter().max().map_or(1, |&c| c as usize + 1),
            max_dense_values: 0,
        };
        Self::on_graph(
            slots,
            tables,
            cfg,
            end,
            max_tokens,
            qlm_wgraph::shared_graph(budgets),
        )
    }

    /// As [`SlotStage::with_checked_tables`], with the slot memory in the document's working graph.
    pub(crate) fn on_graph(
        slots: SlotConfig,
        tables: Arc<ReadTables>,
        cfg: &SlotStageConfig,
        end: u32,
        max_tokens: usize,
        g: qlm_wgraph::SharedGraph,
    ) -> Result<Self, String> {
        let slots = SlotConfig {
            recency: cfg.recency,
            rho: cfg.rho,
            carry: cfg.carry,
            consume: cfg.consume,
            ..slots
        };
        Ok(SlotStage {
            session: SlotSession::on_graph(slots, Some(tables), end, max_tokens, g)?,
            rules: SlotRules::new(cfg.rules.clone()),
            end,
            last: None,
            cond: None,
        })
    }

    pub fn session(&self) -> &SlotSession {
        &self.session
    }
    /// The most recent subject written.
    pub fn last_subject(&self) -> Option<u32> {
        self.last
    }
    /// The condition set by the previous span.
    pub fn condition(&self) -> Option<u32> {
        self.cond
    }

    /// The current span's focus under the rules.
    pub fn focus(&self) -> Vec<u32> {
        let s = &self.session;
        self.rules
            .focus(s.span(), s.config(), s.memory(), self.last)
    }
}

impl ComposeStage for SlotStage {
    fn kind(&self) -> &'static str {
        "slots"
    }
    fn slot_memory(&self) -> Option<&SlotMemory> {
        Some(self.session.memory())
    }
    fn apply(&self, _: &Document, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        self.session.next_log_probs(&lp, &self.focus(), self.cond)
    }
    fn push(&mut self, _: &Document, tok: &Pushed<'_>) -> Result<(), String> {
        let focus = self.focus();
        self.session.push(tok.token, &focus)?;
        if tok.token != self.end {
            return Ok(());
        }
        let s = &self.session;
        let span = s.span();
        let write = self.rules.writes(span);
        let carry = self.rules.focus(span, s.config(), s.memory(), self.last);
        let subject = if write {
            self.rules.subject(span, s.config(), self.last)
        } else {
            None
        };
        let cond = self.rules.condition(span);
        self.session.commit(subject, write, &carry)?;
        if subject.is_some() {
            self.last = subject;
        }
        self.cond = cond;
        Ok(())
    }
}
