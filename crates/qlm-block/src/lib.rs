//! The embedding-native block (FBLOCK), run natively from an immutable checkpoint.
//!
//! The code is laid out as the architecture. Each stage is a module with its own type, and
//! the model ([`model::Model`]) is their composition:
//!
//! ```text
//!  represent      address          route           read            transform        decode
//!  embed.rs   ->  address.rs   ->  route.rs   ->   read.rs    ->   memory.rs   ->   readout/
//!  Embeddings     Addressing       Slot/Route      r = Σ w e(j)     Memory           Readout
//!  e(cur)         + Relevance      Policy                          f([e_cur; r])    softmax(x W)
//!
//!                       provenance.rs: Provenance (every stage's output), Intervention,
//!                                      Counterfactual, Stage, Mode
//!                       session.rs: Session (incremental append-token execution)
//!                       explain.rs: Explanation (one prediction, stage by stage)
//!                       hmm.rs: Hmm (the HMM of contextual roles: the one forward
//!                               filter, used by role.rs)
//!                       interact.rs: Interaction (explicit second-order interactions of the
//!                                    state, added to the columns the readout decodes; optional)
//!
//!  story level (above the sentence block; the block itself is sentence-level):
//!                       story/: StoryState (counts over the story's sentences), StoryMemory
//!                               (fixed tables, fitted coefficients) -> corrections,
//!                               StorySession (a story token by token), score_story;
//!                               StoryRead (cross-sentence attention into the read columns)
//!                       correct.rs: the corrections: additive evidence on the logits, softmax,
//!                                   class-preserving redistribution, in an explicit order
//!
//!  composable sources beside the block (off unless the caller composes them):
//!                       exact/: ExactMemory (exact-context count tables from a token stream,
//!                               read as an interpolated Kneser-Ney distribution)
//!                       mix.rs: composition of two distributions (log-linear, linear, and a
//!                               context-dependent Gate for the linear weight)
//!                       slots/: SlotMemory (a document's key -> slot -> (value, time) store:
//!                               transitions, recency-weighted and successive reads),
//!                               ReadTables (the learned read's statistics, as data),
//!                               SlotSession (the memory along a document, composed with a
//!                               model's distribution)
//!                       span_copy/: SpanCopySession (a copy channel over earlier spans:
//!                               configurable addressing, successive reads with a sharpness
//!                               gate, zero-sum or log-linear application)
//!                       spell/: open vocabulary (SpellVocab: SPELL, EOW and character ids
//!                               after the base's; CharNgram: Witten-Bell tables as data;
//!                               SpellSession: word and spelling mode, the copy memory of
//!                               spellings keyed by context; TextLayer: the checkpoint's
//!                               text layer, "sentences/1", text to ids and back)
//!                       compose/: Composition, ComposedSession (the story session, then
//!                               the stages above in configured order, then the open
//!                               vocabulary, as one session; SlotRules: the slot memory's
//!                               decisions as generic rules over supplied masks)
//!
//!  computation over contextual state (off unless the caller composes it):
//!                       quantity/: QuantityState (quantity records, sentences, the question;
//!                               frame), derive (derivations executed by qlm-alu, scored by a
//!                               caller's DerivationPolicy), Expression (which values are said),
//!                               ValueReadSession (the exact mixture of a backend and the said
//!                               values over the open vocabulary)
//!                       counted_gate.rs: CountedGate (λ from hit/n counts with back-off)
//!                       compare.rs: equality, membership, Comparison (a question's status
//!                               against an entity's slot values), AnswerTable
//!
//!  learning (fit/, over a frozen model; inference never depends on it):
//!                       fit/attention.rs: AttnStep (the attention step's forward pass and
//!                                         parameter gradient, streamed; optional value
//!                                         table separate from the keys: value_table.rs)
//!                       fit/values.rs: ReadGraph (value representations by graph walk)
//!                       fit/hmm.rs: Baum-Welch for Hmm
//!                       fit/interact.rs: the interaction block's outputs and credit
//!                       fit/story_read.rs: the story read over a corpus and its credit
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
//! - **role** (optional, any number of blocks in order): g = (u P - mu) * scl, u the current
//!   word's HMM occurrence role (the forward posterior given the prefix), its static average
//!   role, or the average roles of the routed nodes, read through the route ([`role::Role`]);
//! - **decode:** the linear-softmax readout on x = [e_cur; r; f; g_1; ...].
//!
//! The engine provides computation and counterfactual execution, and the expensive parts of
//! learning (objectives, gradients, EM, graph-walk optimisers in [`fit`]). It does not decide
//! how the model learns: the schedule of credit assignment and refits stays in the research
//! layer.
//!
//! Reference: `q-lm/v6/fblock.py` (the block as fitted) and `q-lm/v6/t2r1.py` (matched
//! slots). f64 throughout; parity with numpy is to a stated tolerance, not bit-identity.

pub mod address;
pub mod attention;
pub mod bench_data;
pub mod capability_address;
pub mod compare;
pub mod compose;
pub mod copy_read;
pub mod correct;
pub mod counted_gate;
pub mod cycle;
pub mod effects;
pub mod embed;
pub mod evidence_read;
pub mod exact;
pub mod execution_contracts;
pub mod explain;
pub mod fit;
pub mod heads;
pub mod hmm;
pub mod interact;
pub mod invoke;
pub mod labelled;
pub mod memory;
pub mod mix;
pub mod model;
pub mod model_library;
pub mod provenance;
pub mod quantity;
pub mod read;
pub mod read_parts;
pub mod readout;
pub mod role;
pub mod route;
pub mod sample;
pub mod sections;
pub mod select;
pub mod session;
pub mod slots;
pub mod span_copy;
pub mod spell;
pub mod state_read;
pub mod story;
pub mod token_graph;

pub use address::{top_k, Addressing, Relevance};
pub use attention::{AttentionConfig, Candidates, Detail, Selection, Weighting};
pub use compare::{AnswerTable, Comparison, QuestionStatus};
pub use compose::{ComposeConfig, ComposeData, ComposeStage, ComposedSession, Composition};
pub use correct::{Classes, Correction, Evidence, Redistribution};
pub use counted_gate::{CountedGate, GateParams};
pub use embed::Embeddings;
pub use exact::{ContextEvidence, ExactConfig, ExactMemory, OrderRows};
pub use explain::{softmax, Candidate, Explanation};
pub use fit::attention::{AttnStep, Bands, Sequences};
pub use fit::interact::InteractionGrads;
pub use fit::plan::ReadPlan;
pub use fit::reads::ReadGrads;
pub use fit::story_read::{StoryCandidates, StoryReadGrads};
pub use fit::values::{Method, ReadGraph, RowOpts, RowResult, Status, SweepStats, Work};
pub use heads::{ContextValue, Head};
pub use hmm::Hmm;
pub use interact::{Interaction, InteractionParts};
pub use memory::{Activation, Memory};
pub use mix::{ExactMix, Gate, GateFeature, MaskTerm};
pub use model::{Arm, Model};
pub use model_library::ModelLibrary;
pub use provenance::{Counterfactual, Eval, Execution, Intervention, Mode, Provenance, Stage};
pub use quantity::{
    derive, AnswerRead, Derivation, DerivationPolicy, Derivations, DeriveConfig, Domain,
    Expression, Operand, QuantityLexicon, QuantityState, Transform, ValueRead, ValueReadConfig,
    ValueReadSession,
};
pub use read_parts::{ReadPart, ReadParts, ReadSource};
pub use readout::Readout;
pub use role::{Role, RoleFilter, RoleKind};
pub use route::{matched_route, node_token, threshold_route, Policy, Route, Slot, START_NODE};
pub use sections::{
    CompositionStage, Dependency, Mixture, ModelSections, NumericSection, ReadPolicySection,
    Sections, SlotRead, SlotSection, SpellSection,
};
pub use session::{Addressed, InspectedCandidate, Inspection, Session};
pub use slots::{Fact, ReadTables, SlotConfig, SlotMemory, SlotSession, SlotView};
pub use span_copy::{
    Apply, CopyScores, FirstGate, LaterReads, SpanCopyConfig, SpanCopySession, SpanReadConfig,
};
pub use spell::{CharNgram, Piece, SpellParams, SpellSession, SpellVocab, TextLayer, TextWord};
pub use story::{
    score_story, story_features, DistanceParts, FeatureRow, Opening, StoryAdmission, StoryContext,
    StoryLimits, StoryMemory, StoryParams, StoryRead, StoryReadParts, StorySession, StoryState,
};
pub use token_graph::{BlockAttention, ReadPath, TokenGraph};
