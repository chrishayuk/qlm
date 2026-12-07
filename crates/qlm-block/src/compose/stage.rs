//! The stage interface and the stages over the base vocabulary.
//!
//! A [`ComposeStage`] transforms the next-token log-probabilities over the base vocabulary at the
//! current position and observes every base token pushed. A pushed token carries its spelling
//! when it stands for a spelled word (the open vocabulary pushes the base's unknown token at the
//! word's end), so a stage that needs the word stream reads the assembled word there.

use super::config::{ExactMixConfig, SlotStageConfig};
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
    /// The distribution at the current position, given the one below the stage.
    fn apply(&self, lp: Vec<f64>) -> Result<Vec<f64>, String>;
    /// Observe a pushed base token.
    fn push(&mut self, tok: &Pushed<'_>) -> Result<(), String>;
    /// The stage's slot memory, if it keeps one (read by stages above the open vocabulary).
    fn slot_memory(&self) -> Option<&SlotMemory> {
        None
    }
}

/// The exact-context memory, mixed log-linearly ([`crate::mix::log_linear`]) with the
/// distribution below. The history starts with the configured prefix.
pub struct ExactStage {
    mem: Arc<ExactMemory>,
    cfg: ExactMixConfig,
    history: Vec<u32>,
}

impl ExactStage {
    pub fn new(mem: Arc<ExactMemory>, cfg: ExactMixConfig) -> Result<Self, String> {
        if let Some(&t) = cfg.prefix.iter().find(|&&t| t as usize >= mem.vocab()) {
            return Err(format!("prefix token {t} outside the memory's vocabulary"));
        }
        let history = cfg.prefix.clone();
        let mut s = ExactStage { mem, cfg, history };
        s.trim();
        Ok(s)
    }

    /// Keep the tokens the memory reads (the last order - 1).
    fn trim(&mut self) {
        let keep = self.mem.config().order.saturating_sub(1);
        if self.history.len() > keep {
            self.history.drain(..self.history.len() - keep);
        }
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }
}

impl ComposeStage for ExactStage {
    fn kind(&self) -> &'static str {
        "exact_log_linear"
    }
    fn apply(&self, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        let p = self.mem.dist(&self.history)?;
        mix::log_linear(&lp, &p, self.cfg.k_base, self.cfg.w, self.cfg.floor)
    }
    fn push(&mut self, tok: &Pushed<'_>) -> Result<(), String> {
        if tok.token as usize >= self.mem.vocab() {
            return Err(format!("token {} outside the memory", tok.token));
        }
        self.history.push(tok.token);
        self.trim();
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
        let slots = SlotConfig {
            recency: cfg.recency,
            rho: cfg.rho,
            carry: cfg.carry,
            consume: cfg.consume,
            ..slots
        };
        Ok(SlotStage {
            session: SlotSession::with_checked_tables(slots, Some(tables), end, max_tokens)?,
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
    fn apply(&self, lp: Vec<f64>) -> Result<Vec<f64>, String> {
        self.session.next_log_probs(&lp, &self.focus(), self.cond)
    }
    fn push(&mut self, tok: &Pushed<'_>) -> Result<(), String> {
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
