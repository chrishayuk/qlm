//! The requests `qlm fit` takes. A base model names no `parent`; a recount of a finished checkpoint names one; the
//! weights of a reuse read over one name it and the read's `gate`.
use super::recount::{self, Recounted};
use super::{fit, Event, Fitted, Prepared, Refusal, Stage};
use crate::fit::reuse;
use crate::sections::EntryPoint;
use serde::de::IgnoredAny;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub enum Task {
    Base(Box<Prepared>),
    Recount(Box<recount::Prepared>),
    /// The weights of a count-and-recency read over the parent ([`reuse::fit`]).
    Reuse(Box<reuse::Request>),
}

/// A finished fit, not yet saved.
pub enum Product {
    Base(Box<Fitted>),
    Recount(Box<Recounted>),
    Reuse(Box<reuse::Fitted>),
}

/// The field that only a request over a finished checkpoint has.
const PARENT: &str = "parent";
/// The field that, beside a parent, only a reuse-read request has.
const REUSE_GATE: &str = "gate";

impl Task {
    /// Read the request, then read and check everything it names, before any fit.
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        let fields: HashMap<String, IgnoredAny> =
            serde_json::from_slice(request).map_err(Refusal::Request)?;
        if fields.contains_key(PARENT) && fields.contains_key(REUSE_GATE) {
            let request = serde_json::from_slice(request).map_err(Refusal::Request)?;
            return Ok(Self::Reuse(Box::new(request)));
        }
        if fields.contains_key(PARENT) {
            let prepared = recount::Prepared::new(request, cancel)?;
            return Ok(Self::Recount(Box::new(prepared)));
        }
        Ok(Self::Base(Box::new(Prepared::new(request, cancel)?)))
    }

    /// The sizes the budgets must cover.
    pub fn summary(&self) -> Value {
        match self {
            Self::Base(p) => p.summary(),
            Self::Recount(p) => p.summary(),
            Self::Reuse(r) => serde_json::json!({"parent_id": r.parent_id, "take": r.take,
                "stories": r.stories.record()}),
        }
    }

    pub fn fit(
        self,
        cancel: &dyn Fn() -> bool,
        report: &dyn Fn(Stage, Event),
    ) -> Result<Product, Refusal> {
        Ok(match self {
            Self::Base(p) => Product::Base(Box::new(fit(*p, cancel, report)?)),
            Self::Recount(p) => Product::Recount(Box::new(p.fit(cancel, report)?)),
            Self::Reuse(r) => {
                let progress = |step, p| report(Stage::of(step), Event::Progress(p));
                let fitted = reuse::fit(*r, cancel, &progress).map_err(Refusal::Reuse)?;
                Product::Reuse(Box::new(fitted))
            }
        })
    }
}

impl Product {
    /// Write the checkpoint and return its id. `engine` is the digest of the running program, and `by` its entry point.
    pub fn save(
        &self,
        out: &Path,
        by: EntryPoint,
        engine: String,
        created: &str,
    ) -> Result<String, Refusal> {
        match self {
            Self::Base(f) => f.save(out, by, engine, created),
            Self::Recount(r) => r.save(out, by, engine, created),
            Self::Reuse(f) => (f.save(out, by, engine, created)).map_err(Refusal::Reuse),
        }
    }
}
