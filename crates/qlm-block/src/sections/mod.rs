//! **Checkpoint sections** of the ported research mechanisms: versioned, optional sections that
//! persist the exact memory, its mixture and mask terms, the slot memory, the span copy channel
//! and the open vocabulary, and the order in which they compose.
//!
//! Every section is a `config.<name>` object with `"version": 1`, its arrays named
//! `<name>_...`, and a feature in `config.requires`; a section and its feature come together
//! (either without the other is refused), so an engine without the section refuses the
//! checkpoint instead of ignoring it. Reals are decimal strings (hashed manifests hold no
//! floats); integer data (keys, ids, counts of the exact memory, masks) are integer arrays, so
//! a checkpoint with sections is format version 2. A checkpoint without sections opens exactly
//! as before ([`Sections::from_checkpoint`] gives [`Sections::is_empty`]).
//!
//! | section | feature | content |
//! |---|---|---|
//! | `exact_memory` | `exact-memory/1` | [`crate::ExactMemory`] tables and parameters ([`exact`]) |
//! | `mixture` | `mixture/1` | [`crate::ExactMix`] and [`crate::MaskTerm`]s ([`mixture`]) |
//! | `slots` | `slots/1` | [`crate::SlotConfig`] data and the read ([`slots`]) |
//! | `spell` | `spell/1` | [`crate::SpellVocab`], [`crate::CharNgram`], [`crate::SpellParams`] ([`spell`]) |
//! | `numeric_read` | `numeric-read/1` | the computation reads above the open vocabulary ([`numeric`]) |
//! | `read_policy` | `read-policy/1` | a named derivation policy's parameters ([`policy`]) |
//! | `read_templates` | `read-templates/1` | the read policy's feature templates, which the engine executes ([`read_templates`]) |
//! | `capabilities` | `capabilities/1` | the model's capability library, by content id, and optionally the promotion provenance of its promoted capabilities ([`crate::ModelLibrary`]; `sections/capabilities.rs`) |
//! | `capability_address` | `capability-address/1` | a fitted [`crate::capability_address::CapabilityAddress`] (its JSON form, content id verified; `sections/capability_address.rs`) |
//! | `execution_contracts` | `execution-contracts/1` | the execution contracts of the library's acquired programs, by content id, and their evidence ([`crate::execution_contracts`]; `sections/execution_contracts.rs`) |
//! | `steps` | `steps/1` | distribution steps and their places in the composition's order, with their operators' model data ([`steps`]) |
//! | `composition` | `composition/1` | the stages in order, innermost first; the exact memory's history prefix and the slot decision rules |
//!
//! `config.composition` is `{"version": 1, "stages": [...]}`, optionally with `"exact_prefix"`
//! (token ids the exact memory's history starts with) and `"slot_rules"` (`{"topic": bool,
//! "pronouns": [ids], "label": id | null, "question": id | null}`, the slot stage's decision
//! rules, [`crate::compose::SlotRules`]). With them the sections are a complete composition:
//! [`crate::compose::Composition::from_sections`].
//!
//! The **model sections** ([`model`]: `readout_refit`, `story_read`, `interaction`,
//! `story_params`) are parts of the base model itself: [`crate::Model::from_checkpoint`] reads
//! them, so the checkpoint's model is the base model with them applied. They are not stages of
//! the composition.
//!
//! Provenance of every section (its sources' sha256 and its writer) is
//! `provenance.sections.<name>`, required by [`write`]; `provenance.dependencies` is the
//! frozen manifest of every file the checkpoint was made from (a list of `{"path", "sha256"}`,
//! hashed into the checkpoint id like the rest of the manifest).
//!
//! The capability library and the capability address are model-graph data, not stages: the numeric read names its capabilities by id,
//! and a composed session writes one Capability node per capability into its document graph. Like the
//! composition sections, the base model does not read it, so [`crate::Model::from_checkpoint`] refuses a
//! checkpoint that has it (Python's `qlm.load` opens the base model alone and exposes the library).
//!
//! The composition sections are data for a composed session; the base model ([`crate::Model`])
//! does not read them, and [`crate::Model::from_checkpoint`] refuses a checkpoint that has them
//! (a composed session loads its base with [`crate::Model::from_checkpoint_base_only`]).

mod capabilities;
mod capability_address;
mod composition;
mod consistency;
mod dependency;
pub mod exact;
mod execution_contracts;
mod fields;
pub mod interaction;
pub mod mixture;
pub mod model;
pub mod numeric;
mod parts;
pub mod policy;
pub mod read_templates;
pub mod readout_refit;
pub mod readout_rows;
pub mod segmentation;
pub mod slots;
pub mod spell;
mod stage;
pub mod steps;
mod steps_copy;
pub mod story_params;
pub mod story_read;
mod write;

pub use dependency::Dependency;
pub use mixture::Mixture;
pub use model::{ModelSections, MODEL_FEATURES};
pub use numeric::NumericSection;
pub use policy::ReadPolicySection;
pub use read_templates::{ReadTemplates, ScorerParamNames};
pub use segmentation::SegmentationSection;
pub use slots::{SlotRead, SlotSection};
pub use spell::SpellSection;
pub use stage::CompositionStage;
pub use steps::{StepPlace, StepRead, StepSection};
pub use write::{replace, write};

use crate::capability_address::CapabilityAddress;
use crate::compose::SlotRulesConfig;
use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::model_library::ModelLibrary;
use parts::feature_of;
use qlm_format::Checkpoint;
use serde_json::Value;

/// (section name, feature) of every composition section (the model sections are
/// [`MODEL_FEATURES`]).
pub const FEATURES: &[(&str, &str)] = &[
    (exact::NAME, "exact-memory/1"),
    (mixture::NAME, "mixture/1"),
    (slots::NAME, "slots/1"),
    (spell::NAME, "spell/1"),
    (numeric::NAME, "numeric-read/1"),
    (policy::NAME, "read-policy/1"),
    (read_templates::NAME, "read-templates/1"),
    (capabilities::NAME, "capabilities/1"),
    (capability_address::NAME, "capability-address/1"),
    (execution_contracts::NAME, "execution-contracts/1"),
    (steps::NAME, "steps/1"),
    (COMPOSITION, "composition/1"),
];

const COMPOSITION: &str = "composition";

/// (section name, feature) of the text sections: data for the text layer, read by every loader (neither a composition
/// stage nor a part of the base model, so the base model loader accepts them).
pub const TEXT_FEATURES: &[(&str, &str)] = &[(segmentation::NAME, "segmentation/1")];

/// The sections of a checkpoint (all optional).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sections {
    /// Shared ([`Arc`]): a composition built from these sections holds the same tables, not a copy.
    pub exact: Option<std::sync::Arc<ExactMemory>>,
    pub mixture: Option<Mixture>,
    pub slots: Option<SlotSection>,
    pub spell: Option<SpellSection>,
    pub numeric: Option<NumericSection>,
    pub read_policy: Option<ReadPolicySection>,
    /// What the engine computes from the read policy's parameters; without it the policy is the
    /// caller's.
    pub read_templates: Option<ReadTemplates>,
    /// The model's capability library (section `capabilities`), checked and resolved.
    pub capabilities: Option<ModelLibrary>,
    /// A fitted capability address over the library's capabilities (section `capability_address`), its content id
    /// verified.
    pub capability_address: Option<CapabilityAddress>,
    /// The execution contracts of the library's acquired programs and their evidence (section
    /// `execution_contracts`), checked against the library.
    pub execution_contracts: Option<ExecutionContracts>,
    /// The stages in composition order, innermost (next to the base model) first; empty
    /// exactly when there are no composition sections.
    pub composition: Vec<CompositionStage>,
    /// Tokens the exact memory's history starts with (part of the composition section).
    pub exact_prefix: Vec<u32>,
    /// The slot stage's decision rules (part of the composition section).
    pub slot_rules: Option<SlotRulesConfig>,
    /// Distribution steps and their places in the composition's order (section `steps`).
    pub steps: Vec<StepSection>,
    /// The model sections (parts of the base model, read by [`crate::Model`]).
    pub model: ModelSections,
    /// How the checkpoint's text is cut into tokens (section `segmentation`); without it, [`segmentation::TEXT_1`].
    pub segmentation: Option<SegmentationSection>,
}

impl Sections {
    pub fn is_empty(&self) -> bool {
        *self == Sections::default()
    }

    /// The checkpoint's capability library as it is executed: held to the checkpoint's execution contracts when it
    /// has them (every capability it offers then runs under its contract, and one without a contract is refused),
    /// unchanged otherwise. This is the library to give the cycle, `invoke` or a derivation; `capabilities` alone
    /// is the stored section.
    pub fn library(&self) -> std::result::Result<Option<ModelLibrary>, String> {
        let Some(l) = &self.capabilities else {
            return Ok(None);
        };
        match &self.execution_contracts {
            Some(c) => l.clone().with_execution_contracts(c.clone()).map(Some),
            None => Ok(Some(l.clone())),
        }
    }

    /// The provenance of section `name` (`provenance.sections.<name>`), if recorded.
    pub fn provenance<'a>(ck: &'a Checkpoint, name: &str) -> Option<&'a Value> {
        ck.provenance().get("sections").and_then(|s| s.get(name))
    }
}
