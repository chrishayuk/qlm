//! Either request `qlm fit` takes. The one that builds on a finished checkpoint names a `parent`; a base model has none.
use super::recount::{self, Recounted};
use super::{fit, Event, Fitted, Prepared, Refusal, Stage};
use crate::sections::EntryPoint;
use serde::de::IgnoredAny;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub enum Task {
    Base(Box<Prepared>),
    Recount(Box<recount::Prepared>),
}

/// A finished fit, not yet saved.
pub enum Product {
    Base(Box<Fitted>),
    Recount(Box<Recounted>),
}

/// The field that only a request over a finished checkpoint has.
const PARENT: &str = "parent";

impl Task {
    /// Read the request, then read and check everything it names, before any fit.
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        let fields: HashMap<String, IgnoredAny> =
            serde_json::from_slice(request).map_err(Refusal::Request)?;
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
        }
    }
}
