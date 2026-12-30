//! The embedding-native block (FBLOCK), run natively from a saved model.
//!
//! The code is laid out as the architecture. Each stage is a module with its own type, and
//! the model ([`model::Model`]) is their composition:
//!
//! ```text
//!  represent      address          route           read            transform        decode
//!  embed.rs   ->  address.rs   ->  route.rs   -> token_graph/read.rs ->   memory.rs   ->   readout/
//!  Embeddings     Addressing       Slot/Route      r = Σ w e(j)     Memory           Readout
//!  e(cur)         + Relevance      Policy                          f([e_cur; r])    softmax(x W)
//!
//!                       provenance.rs: Provenance (every stage's output), Intervention,
//!                                      Counterfactual, Stage, Mode
//!                       session.rs: Session (incremental append-token execution)
//!                       explain.rs: Explanation (one prediction, stage by stage)
//!
//!  story level (above the sentence block; the block itself is sentence-level):
//!                       story/: StorySession (a story token by token, sentence by sentence)
//!
//!  composable sources beside the block (off unless the caller composes them):
//!                       exact/: ExactMemory (exact-context count tables from a token stream,
//!                               read as an interpolated Kneser-Ney distribution)
//!                       mix.rs: composition of two distributions (log-linear, linear, and a
//!                               context-dependent Gate for the linear weight)
//!                       spell/: TextLayer, the model's text layer ("sentences/1", "document/1"), text to ids and
//!                               back
//!                       compose/: Composition, ComposedSession (the story session, then
//!                               the stages above in configured order, as one session)
//!
//!  computation over the working graph (off unless the model has graph calls):
//!                       quantity/: Result nodes and their derivations; the supplied ALU operations
//!                       cycle/, invoke/: the one bounded cycle and capability invocation
//!
//!  learning (fit/, over a frozen model; inference never depends on it):
//!                       fit/base, fit/native: the base model with an exact memory (`qlm fit`)
//!                       fit/occurrence, reuse, clauses, selected: the acquired reads
//!                                         (`qlm acquire`)
//!                       fit/embed.rs, fit/relevance.rs: embeddings and relevance
//!                       readout/linear.rs: the readout's objective and gradients, with its
//!                                          forward kernels
//! ```
//!
//! Per position t of a sentence (tokens, END last), predicting `seq[t]`:
//! - **represent:** the current node (START at t = 0, else `seq[t-1]`), its embedding;
//! - **address:** s(t, j) = (q_cur M) . k_j + bb[band] + q_cur . qb[band] (qb optional), for
//!   every earlier node j < t - 1;
//! - **route:** read slots (node, weight) under a [`route::Policy`]: the fitted threshold
//!   rule, matched slots ranked by another relevance, or explicit routes;
//! - **read:** r = Σ weight · e(node);
//! - **transform** (F2/F3): the key-value memory on [e_cur; r];
//! - **decode:** the linear-softmax readout on x = [e_cur; r; f].
//!
//! The engine provides computation and counterfactual execution, and the expensive parts of
//! learning (objectives, gradients, EM, graph-walk optimisers in [`fit`]). It does not decide
//! how the model learns: the schedule of credit assignment and refits stays in the research
//! layer.
//!
//! Reference: `q-lm/v6/fblock.py` (the block as fitted) and `q-lm/v6/t2r1.py` (matched
//! slots). f64 throughout; parity with numpy is to a stated tolerance, not bit-identity.

/// The engine's source revision: the git commit it was built from ("-dirty" with local changes to the engine), or
/// "unknown" outside a checkout. Every saved model records it.
pub const ENGINE_REVISION: &str = env!("QLM_ENGINE_REVISION");

pub mod address;
pub mod attention;
pub mod bench_data;
mod bounds;
pub mod canonical;
pub mod capability_address;
pub mod clause_read;
pub mod compose;
pub mod copy_read;
pub mod cycle;
pub mod declared;
pub mod embed;
pub mod evidence_read;
pub mod exact;
pub mod execution_contracts;
pub mod explain;
pub mod fit;
pub mod invoke;
pub mod lexical;
pub mod maths;
pub mod memory;
pub mod mix;
pub mod model;
pub mod model_library;
pub mod occurrence;
pub mod provenance;
pub mod quantity;
pub mod read_parts;
pub mod readout;
pub mod reads;
pub mod route;
pub mod sample;
pub mod saved;
pub mod sections;
pub mod select;
pub mod selected_read;
pub mod session;
pub mod spell;
pub mod state;
pub mod state_read;
pub mod story;
pub mod token_graph;
pub mod versions;

pub use address::{top_k, Addressing, Relevance};
pub use attention::{AttentionConfig, Candidates, Detail, Selection, Weighting};
pub use compose::{ComposeConfig, ComposeData, ComposedSession, Composition};
pub use cycle::PolicyIdentity;
pub use embed::Embeddings;
pub use exact::{ContextEvidence, ExactConfig, ExactMemory, OrderRows};
pub use explain::{softmax, Candidate, Explanation, NO_DISTRIBUTION};
pub use memory::{Activation, Memory};
pub use mix::{ExactMix, Gate, GateFeature, MaskTerm};
pub use model::{Arm, Model};
pub use model_library::ModelLibrary;
pub use provenance::{Counterfactual, Eval, Execution, Intervention, Mode, Provenance, Stage};
pub use quantity::{Domain, Transform};
pub use read_parts::{ReadPart, ReadParts, ReadSource};
pub use readout::Readout;
pub use route::{matched_route, node_token, Policy, Route, Slot, START_NODE};
pub use sections::{CompositionStage, Mixture, Sections};
pub use session::{Addressed, InspectedCandidate, Inspection, Session};
pub use spell::{TextLayer, TextWord};
pub use story::{story_features, FeatureRow, StoryLimits, StorySession};
pub use token_graph::{BlockAttention, TokenGraph};

#[cfg(test)]
#[path = "../tests/dependencies/panel.rs"]
mod dependency_panel;
