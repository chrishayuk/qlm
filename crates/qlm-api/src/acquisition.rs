//! Acquisition through the supported library route: acquire a model from documents ([`acquire`], with the caller's
//! budgets, cancellation and ledger callback), answer requests against it before it is saved ([`before_save`]),
//! and save it ([`save`]).
//!
//! [`save`] records its own entry point ([`BY`]) and the sha256 of the running program ([`crate::engine_digest`]): the
//! caller chooses neither. [`unsaved`] is the model [`save`] would publish, made by the same code and with the same
//! name, and [`before_save`] loads it through [`Loaded::of`], the route a saved model takes from [`crate::load`]: one
//! evaluator, [`Loaded::answer`], answers both.
use crate::saved::{EntryPoint, Maker, Opened, Pin};
use crate::Loaded;
use serde_json::Value;
use std::path::Path;

pub use qlm_block::fit::occurrence::{acquire, fit_on, Acquired, Estimate, Limits, Refusal, Trial};

/// What [`save`] records as the entry point.
pub const BY: EntryPoint = EntryPoint::AcquisitionApi;

fn maker(created: &str) -> Result<Maker<'_>, Refusal> {
    Ok(Maker {
        by: BY,
        engine: crate::engine_digest().map_err(Refusal::Engine)?,
        created,
    })
}

/// Publish `acquired` in a new repository at `out`, recording this route as its entry point and the running program's
/// sha256 as its engine. Refuses an existing `out` and leaves it untouched. Names the revision.
pub fn save(acquired: &Acquired, out: &Path, created: &str) -> Result<Pin, Refusal> {
    acquired.save(out, maker(created)?)
}

/// The model [`save`] would publish with the same `created`, made by the same code and under the same name.
pub fn unsaved(acquired: &Acquired, created: &str) -> Result<Opened, Refusal> {
    Ok(acquired.made().unsaved(maker(created)?)?)
}

/// The model [`save`] would publish, loaded as [`crate::load`] loads a saved one, and its header: what a cold open of
/// the saved model answers, before it is saved. A refusal to load is an engine refusal.
pub fn before_save(
    acquired: &Acquired,
    created: &str,
    max_tokens: usize,
) -> Result<(Loaded, Value), Refusal> {
    let opened = unsaved(acquired, created)?;
    Loaded::of(opened, max_tokens).map_err(|e| Refusal::Engine(e.to_string()))
}
