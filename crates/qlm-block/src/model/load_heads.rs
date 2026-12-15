//! Loading further heads (`heads/1`) and the primary head's contextual value
//! (`context-value/1`); see [`crate::heads`].
//!
//! - `context-value/1`: array `context`, din x d with din = d + the role columns' width (the
//!   first-pass state).
//! - `heads/1`: `config.heads`, a non-empty list of `{prefix, attention}` (other keys are
//!   provenance), in the order their reads are summed. A head's arrays are `<prefix>_m`
//!   (q1 x q1), `<prefix>_bb` (4), optional `<prefix>_qb` (4 x q1), `<prefix>_values` (the
//!   embedding's shape) and optional `<prefix>_context` (din x d).
//!
//! Refused: an array without its requirement or the requirement without its arrays; misshapen
//! or non-finite arrays; unknown `<prefix>_` arrays; repeated or nested prefixes; a model with
//! the memory stage or without attention.

use super::source::Source;
use super::Model;
use crate::address::Relevance;
use crate::attention::AttentionConfig;
use crate::embed::Embeddings;
use crate::heads::{ContextValue, Head};
use qlm_format::{Array, Error, Result};

pub const HEADS_FEATURE: &str = "heads/1";
pub const CONTEXT_FEATURE: &str = "context-value/1";

fn bad<T>(s: String) -> Result<T> {
    Err(Error::Format(s))
}

pub(super) fn finite(a: &Array, name: &str) -> Result<()> {
    match a.data.iter().position(|x| !x.is_finite()) {
        Some(i) => bad(format!("{name} has a non-finite entry at {i}")),
        None => Ok(()),
    }
}

/// An array the model keeps (moved out of a taken checkpoint), checked for shape and finiteness.
fn shaped(ck: &Source, name: &str, shape: &[usize]) -> Result<Array> {
    if !ck.contains(name) {
        return bad(format!("{name} is missing"));
    }
    let a = ck.take(name)?;
    if a.shape != shape {
        return bad(format!("{name} is {:?}, expected {shape:?}", a.shape));
    }
    finite(&a, name)?;
    Ok(a)
}

fn context_of(ck: &Source, name: &str, m: &Model) -> Result<ContextValue> {
    let (din, d) = (m.first_pass_width(), m.d());
    let a = shaped(ck, name, &[din, d])?;
    ContextValue::new(din, d, a.data).map_err(Error::Format)
}

impl Model {
    /// Adds the checkpoint's contextual value and further heads (if any) to a loaded model.
    pub(super) fn with_heads_from(mut self, ck: &Source) -> Result<Self> {
        let req = ck.requires()?;
        let wants = |f: &str| req.iter().any(|r| r == f);
        let (want_ctx, want_heads) = (wants(CONTEXT_FEATURE), wants(HEADS_FEATURE));
        let has_ctx = ck.contains("context");
        let list = ck.config("heads");
        if has_ctx != want_ctx {
            return bad(format!(
                "a context array and {CONTEXT_FEATURE} in config.requires come together"
            ));
        }
        if list.is_some() != want_heads {
            return bad(format!(
                "config.heads and {HEADS_FEATURE} in config.requires come together"
            ));
        }
        if !want_ctx && !want_heads {
            return Ok(self);
        }
        if self.memory.is_some() || !self.arm.attention {
            return bad(
                "further heads and contextual values need attention and no memory stage".into(),
            );
        }
        if want_ctx {
            let _r = ck.reading("context");
            self.context = Some(context_of(ck, "context", &self)?);
        }
        if let Some(list) = list {
            let items = list
                .as_array()
                .filter(|l| !l.is_empty())
                .ok_or(Error::Format(
                    "config.heads must be a non-empty list".into(),
                ))?;
            let q1 = self.address.q1;
            let mut prefixes: Vec<String> = Vec::new();
            for it in items {
                let p = it
                    .get("prefix")
                    .and_then(|v| v.as_str())
                    .filter(|p| !p.is_empty())
                    .ok_or(Error::Format("each head needs a prefix".into()))?;
                if p == "context"
                    || prefixes.iter().any(|q| {
                        q.starts_with(&format!("{p}_")) || p.starts_with(&format!("{q}_")) || q == p
                    })
                {
                    return bad(format!("head prefix {p} repeats or nests"));
                }
                let _r = ck.reading(format!("heads.{p}"));
                let attention = match it.get("attention") {
                    Some(v) => AttentionConfig::from_json(v).map_err(Error::Format)?,
                    None => return bad(format!("head {p} has no attention section")),
                };
                let m = shaped(ck, &format!("{p}_m"), &[q1, q1])?;
                let bb = shaped(ck, &format!("{p}_bb"), &[4])?;
                let qb = if ck.contains(&format!("{p}_qb")) {
                    Some(shaped(ck, &format!("{p}_qb"), &[4, q1])?.data)
                } else {
                    None
                };
                let e = &self.embed;
                let vals = shaped(ck, &format!("{p}_values"), &[e.rows(), e.d()])?;
                let context = if ck.contains(&format!("{p}_context")) {
                    Some(context_of(ck, &format!("{p}_context"), &self)?)
                } else {
                    None
                };
                let known = ["m", "bb", "qb", "values", "context"];
                if let Some(x) = ck.names().into_iter().find(|k| {
                    k.strip_prefix(&format!("{p}_"))
                        .is_some_and(|rest| !known.contains(&rest))
                }) {
                    return bad(format!("{x} is not an array of head {p}"));
                }
                self.heads.push(Head {
                    relevance: Relevance {
                        m: m.data,
                        bb: [bb.data[0], bb.data[1], bb.data[2], bb.data[3]],
                        qb,
                    },
                    attention,
                    values: Embeddings::dense(self.d(), vals.data),
                    context,
                });
                prefixes.push(p.to_string());
            }
        }
        Ok(self)
    }
}
