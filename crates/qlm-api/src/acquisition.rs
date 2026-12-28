//! Acquisition through the supported library route: acquire a model from documents ([`acquire`], with the caller's
//! budgets, cancellation and ledger callback), answer requests against it before it is written ([`before_save`]),
//! and save it ([`save`]).
//!
//! [`save`] records its own entry point ([`ENTRY_POINT`]) and the sha256 of the running program
//! ([`crate::engine_digest`]): the caller chooses neither. [`unsaved`] is the checkpoint [`save`] would write, built by
//! the same code (the same manifest and checkpoint id), and [`before_save`] loads it through
//! [`Loaded::from_checkpoint`], the route a saved checkpoint takes from [`crate::load`]: one evaluator,
//! [`Loaded::answer`], answers both.
use crate::{Checkpoint, Loaded};
use qlm_block::sections::EntryPoint;
use serde_json::Value;
use std::path::Path;

pub use qlm_block::fit::occurrence::{acquire, fit_on, Acquired, Estimate, Limits, Refusal, Trial};

/// The name [`save`] records as `provenance.entry_point`.
pub const ENTRY_POINT: &str = "qlm_api::acquisition::save";
const BY: EntryPoint = EntryPoint::AcquisitionApi;

fn engine() -> Result<String, Refusal> {
    crate::engine_digest().map_err(Refusal::Engine)
}

/// Write `acquired` at `out`, recording this route as its entry point and the running program's sha256 as its engine
/// hash. Refuses an existing `out` and leaves it untouched. Returns the checkpoint id.
pub fn save(acquired: &Acquired, out: &Path, created: &str) -> Result<String, Refusal> {
    acquired.save(out, BY, engine()?, created)
}

/// The checkpoint [`save`] would write with the same `created`, assembled by the same code and not written: the same
/// manifest and checkpoint id, with an empty path.
pub fn unsaved(acquired: &Acquired, created: &str) -> Result<Checkpoint, Refusal> {
    acquired.unsaved(BY, engine()?, created)
}

/// The model [`save`] would write, loaded as [`crate::load`] loads a saved one, and its header: what a cold open of
/// the saved checkpoint answers, before it is written. A refusal to load is an engine refusal.
pub fn before_save(
    acquired: &Acquired,
    created: &str,
    max_tokens: usize,
) -> Result<(Loaded, Value), Refusal> {
    let ck = unsaved(acquired, created)?;
    Loaded::from_checkpoint(&ck, max_tokens).map_err(|e| Refusal::Engine(e.to_string()))
}
