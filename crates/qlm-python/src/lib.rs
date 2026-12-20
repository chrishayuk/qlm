//! Python bindings for the Q-LM engine: `import qlm`.
//!
//! One module per bound area:
//! - [`graph`]: the working graph and lift counting (`q-lm/v4/wgraph.py` semantics, `TIE = "node"`);
//! - [`graph_state`]: the working graph's typed state (node kinds, exact attributes, typed edges,
//!   provenance, budgets, `NodeRef`, `StateError`);
//! - [`graph_address`]: the common addressing contract (`Lift`, `Same`, `HasValue`, `Follow`,
//!   `Back`, `normalise`);
//! - [`graph_dense`]: dense node features (`Graph.declare_dense` / `set_dense` / `address_dense` /
//!   `read_dense` / `set_dense_transformed`, `apply_matrix`);
//! - [`decoder`]: the working graph line's signed log-linear decoder (`Decoder`);
//! - [`hmm`]: the HMM of contextual roles (`Hmm`);
//! - [`metrics`]: metrics and watchable run directories;
//! - [`block`]: the embedding-native block (`BlockModel`: checkpoints, traced execution,
//!   counterfactual replay) and `checkpoint_manifest`; [`args`] converts its arguments;
//! - [`readout`]: the linear-softmax readout's objective and gradients (`linear_*`);
//! - [`attention`]: the attention step's forward pass and parameter gradient (`AttentionStep`,
//!   `attn_queries`);
//! - [`values`]: value learning by graph walk (`ReadGraph`);
//! - [`interact`]: the interaction block (`Interaction`: outputs and credit);
//! - [`state`]: execution state: incremental sessions (`Session`) and role-block state;
//! - [`story`]: story execution (`StorySession`, `score_stories`) and the story checkpoint
//!   section (`story_section`);
//! - [`features`]: every position's state and separate reads (`BlockModel.story_features`, streamed
//!   in bounded batches; `StorySession.inspect`, one position with its addressing);
//! - [`story_read`]: the story read (`StoryRead`, `StoryCandidates`: cross-sentence attention);
//! - [`exact`]: the exact-context memory (`ExactMemory`) and distribution mixtures
//!   (`mix_log_linear`, `mix_linear`, `Gate`);
//! - [`slots`]: the slot memory (`SlotSession`, `SlotTables`: a document's key -> slot
//!   store and its learned read);
//! - [`spell`]: the open vocabulary (`SpellVocab`, `CharNgram`, `SpellSession`);
//! - [`compose`]: the native composition (`Composition`, `ComposedSession`: the story session,
//!   the stages above and the open vocabulary as one session);
//! - [`call`]: capability execution (`call_operation`, `capability_id`, `Library`);
//! - [`trace`]: per-step execution records of a call (`trace_call`, `Library.trace`);
//! - [`effects`]: effects (`Effect`, `EntityState`, `EffectRefusal`, `observe`, `current_state`, `versions`,
//!   `apply_effect`, `acquire_effect`);
//! - [`acquire`]: capability acquisition and library merging in-process (`acquire`, `merge`);
//! - [`modes`]: labelled execution (`ModeExecutor`, `EXECUTION_MODES`, `step_allowance`: every call supplied,
//!   acquired, verified or unverified-native, or refused, and the account by mode);
//! - [`quantity_graph`]: capabilities offered to derivations (`Capability`) and quantity state on
//!   the working graph (`derive_on_graph`, `answer_values`);
//! - [`sections`]: checkpoint sections (`write_sections`, `CheckpointSections`);
//! - [`steps`]: the block's computational steps one call at a time (`tokenize`, `pull`, the
//!   three score parts, `weigh`, `read`, `logits`, `nearest`, `explain`, `logit_parts`), which
//!   the `qlm` Python package composes.
//!
//! The same library is the extension module `qlm` (a standalone `qlm.so`, the research layer's
//! convention) and `qlm._engine` (inside the installable `qlm` package, whose submodules re-export
//! it by architectural concept: `qlm.graph`, `qlm.capabilities`, `qlm.learn`, `qlm.block`,
//! `qlm.observe`, `qlm.transitional`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod acquire;
mod address_table;
mod args;
mod attention;
mod block;
mod call;
mod capability_address;
mod compare;
mod compose;
mod compose_edit;
mod compose_edit_requests;
mod compose_graph;
mod compose_numeric;
mod cycle;
mod decoder;
mod effects;
mod embed_fit;
mod exact;
mod features;
mod graph;
mod graph_address;
mod graph_dense;
mod graph_state;
mod heads;
mod hmm;
mod interact;
mod invoke;
mod metrics;
mod modes;
mod native_fit;
mod promote;
mod quantity;
mod quantity_graph;
mod readout;
mod relevance_fit;
mod sections;
mod sections_native;
mod sections_write;
mod slots;
mod spell;
mod stamped;
mod state;
mod steps;
mod story;
mod story_read;
mod text;
mod trace;
mod values;

fn to_py_json(py: Python<'_>, v: &serde_json::Value) -> PyResult<Py<PyAny>> {
    let json = py.import("json")?;
    Ok(json
        .call_method1("loads", (serde_json::to_string(v).expect("serialisable"),))?
        .unbind())
}

fn from_py_json(py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let s: String = py.import("json")?.call_method1("dumps", (o,))?.extract()?;
    serde_json::from_str(&s).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn qlm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

/// The engine inside the `qlm` package (`qlm/_engine`); `qlm/__init__.py` re-exports it.
#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    graph::register(m)?;
    address_table::register(m)?;
    capability_address::register(m)?;
    graph_state::register(m)?;
    graph_address::register(m)?;
    graph_dense::register(m)?;
    embed_fit::register(m)?;
    relevance_fit::register(m)?;
    hmm::register(m)?;
    metrics::register(m)?;
    decoder::register(m)?;
    block::register(m)?;
    readout::register(m)?;
    native_fit::register(m)?;
    values::register(m)?;
    attention::register(m)?;
    state::register(m)?;
    story::register(m)?;
    features::register(m)?;
    steps::register(m)?;
    heads::register(m)?;
    interact::register(m)?;
    story_read::register(m)?;
    exact::register(m)?;
    slots::register(m)?;
    spell::register(m)?;
    text::register(m)?;
    quantity::register(m)?;
    compare::register(m)?;
    sections::register(m)?;
    compose::register(m)?;
    call::register(m)?;
    acquire::register(m)?;
    quantity_graph::register(m)?;
    invoke::register(m)?;
    modes::register(m)?;
    trace::register(m)?;
    effects::register(m)?;
    cycle::register(m)?;
    promote::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // The engine source revision this module was built from (checkpoint provenance).
    m.add("ENGINE_REVISION", qlm_format::ENGINE_REVISION)?;
    Ok(())
}
