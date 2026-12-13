//! **Slot decision rules.** The decisions [`crate::SlotSession`] leaves to its caller (a span's
//! focus, its subject, whether it writes, the condition it sets for the next span), as generic
//! rules over supplied data:
//!
//! - the **entity** mask (keys addressable by data: the slot configuration's `addressable`);
//! - the **content** mask (tokens that can be values: the slot configuration's `value`);
//! - a **pronoun** token set (each stands for the most recent subject);
//! - a **label** token (the ":" of "label :"; the token before it is a label, never a key);
//! - a **question** token (a span containing it writes nothing and sets the condition);
//! - the **topic** flag (a span's subject may be the first token after its last label).
//!
//! The rules (with `last` the most recent subject written, and "keys" the tokens the memory
//! holds):
//! - **focus(span):** in order, every token not followed by the label token that is an entity
//!   or (with topic) a key of the memory (`in_memory`); a pronoun contributes `last` (when there is one);
//! - **subject(span):** with topic, the token after the last label (the first token if none):
//!   `last` if it is a pronoun and there is a last subject, else itself if it is content;
//!   otherwise the first token not followed by the label token that is an entity, or a pronoun
//!   (giving `last`), whichever comes first; none if there is none;
//! - **writes(span):** the span is not empty and holds no question token;
//! - **condition(span):** for a question, the token after the last label (the first token when
//!   the span ends with the label); none otherwise.
//!
//! Which tokens are entities, content or pronouns is data from the research layer; the engine
//! holds no word lists.
//!
//! Reference: `q-lm-arch/v6/state.py` (`_StS._subject`, `_StS._focus`, `_StS._commit`).

use super::config::SlotRulesConfig;
use crate::slots::SlotConfig;

/// The rules with their data (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct SlotRules {
    pub cfg: SlotRulesConfig,
}

fn is(mask: &[bool], t: u32) -> bool {
    mask.get(t as usize).copied().unwrap_or(false)
}

impl SlotRules {
    pub fn new(cfg: SlotRulesConfig) -> Self {
        SlotRules { cfg }
    }

    fn pronoun(&self, t: u32) -> bool {
        self.cfg.pronouns.contains(&t)
    }

    /// Whether span[j] is a label (followed by the label token).
    fn labelled(&self, span: &[u32], j: usize) -> bool {
        self.cfg.label.is_some() && span.get(j + 1).copied() == self.cfg.label
    }

    /// The position after the span's last label token (0 if none).
    fn after_label(&self, span: &[u32]) -> usize {
        match self.cfg.label {
            Some(l) => span.iter().rposition(|&w| w == l).map_or(0, |i| i + 1),
            None => 0,
        }
    }

    /// The keys a span addresses.
    pub fn focus(
        &self,
        span: &[u32],
        slots: &SlotConfig,
        in_memory: impl Fn(u32) -> bool,
        last: Option<u32>,
    ) -> Vec<u32> {
        let mut q = Vec::new();
        for (j, &w) in span.iter().enumerate() {
            if self.labelled(span, j) {
                continue;
            }
            if is(&slots.addressable, w) || (self.cfg.topic && in_memory(w)) {
                q.push(w);
            } else if self.pronoun(w) {
                if let Some(e) = last {
                    q.push(e);
                }
            }
        }
        q
    }

    /// The span's subject.
    pub fn subject(&self, span: &[u32], slots: &SlotConfig, last: Option<u32>) -> Option<u32> {
        if self.cfg.topic {
            let p = self.after_label(span);
            if let Some(&w) = span.get(p) {
                if self.pronoun(w) && last.is_some() {
                    return last;
                }
                if is(&slots.value, w) {
                    return Some(w);
                }
            }
        }
        for (j, &w) in span.iter().enumerate() {
            if self.labelled(span, j) {
                continue;
            }
            if is(&slots.addressable, w) {
                return Some(w);
            }
            if self.pronoun(w) && last.is_some() {
                return last;
            }
        }
        None
    }

    fn question(&self, span: &[u32]) -> bool {
        self.cfg.question.is_some_and(|q| span.contains(&q))
    }

    /// Whether the span writes a transition.
    pub fn writes(&self, span: &[u32]) -> bool {
        !span.is_empty() && !self.question(span)
    }

    /// The condition a span sets for the next one.
    pub fn condition(&self, span: &[u32]) -> Option<u32> {
        if !self.question(span) {
            return None;
        }
        let cut = self.after_label(span);
        Some(*span.get(cut).unwrap_or(&span[0]))
    }
}
