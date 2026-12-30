//! The requests `qlm fit` takes. A composed read's fit names its `task` ([`super::composed`]); otherwise the one that
//! builds on a finished model names a `parent`, and a base model has none.
use super::composed::{self, Composed};
use super::recount;
use super::{fit, Event, Prepared, Refusal, Stage};
use crate::saved::{EntryPoint, Made, Maker};
use knotrail::Pin;
use serde::de::IgnoredAny;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub enum Task {
    Base(Box<Prepared>),
    Recount(Box<recount::Prepared>),
    Composed(Box<Composed>),
}

/// A finished fit, not yet saved.
pub enum Product {
    Base(Box<Made>),
    Recount(Box<Made>),
    Composed(Box<composed::Fitted>),
}

/// The field that only a request over a finished model has.
const PARENT: &str = "parent";

impl Task {
    /// Read the request, then, for a base fit or a recount, read and check everything it names before any fit. A
    /// composed read's request is checked for its form only; its parent and texts are opened when its fit starts.
    pub fn new(request: &[u8], cancel: &dyn Fn() -> bool) -> Result<Self, Refusal> {
        if let Some(c) = Composed::read(request)? {
            return Ok(Self::Composed(Box::new(c)));
        }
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
            Self::Composed(c) => c.summary(),
        }
    }

    pub fn fit(
        self,
        cancel: &(dyn Fn() -> bool + Sync),
        report: &dyn Fn(Stage, Event),
    ) -> Result<Product, Refusal> {
        Ok(match self {
            Self::Base(p) => Product::Base(Box::new(fit(*p, cancel, report)?)),
            Self::Recount(p) => Product::Recount(Box::new(p.fit(cancel, report)?)),
            Self::Composed(c) => Product::Composed(Box::new(c.fit(cancel, report)?)),
        })
    }
}

impl Product {
    /// Publish the model and name its revision. `engine` is the digest of the running program. The entry point recorded
    /// is the product's own: `qlm fit` for a base model, `qlm fit` with a parent for a recount, and the task for a
    /// composed read; no caller can supply another.
    pub fn save(&self, out: &Path, engine: Pin, created: &str) -> Result<Pin, Refusal> {
        let maker = |by| Maker {
            by,
            engine,
            created,
        };
        Ok(match self {
            Self::Base(m) => m.save(out, maker(EntryPoint::FitCommand))?,
            Self::Recount(m) => m.save(out, maker(EntryPoint::RecountCommand))?,
            Self::Composed(c) => c.save(out, engine, created)?,
        })
    }

    /// What a composed read's fit measured, for the final report; None for a base fit or a recount.
    pub fn report(&self) -> Option<Value> {
        match self {
            Self::Composed(c) => Some(c.report()),
            _ => None,
        }
    }
}
