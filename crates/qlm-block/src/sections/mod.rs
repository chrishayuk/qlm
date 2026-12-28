//! **Checkpoint sections** of the ported research mechanisms: versioned, optional sections that
//! persist the exact memory, its mixture and mask terms, the slot memory, the span copy channel
//! and the open vocabulary, and the order in which they compose.
//!
//! Every section is a versioned `config.<name>` object, its arrays named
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
//! | `numeric_read` | `numeric-read/2` | the computation reads above the open vocabulary ([`numeric`]) |
//! | `read_policy` | `read-policy/1` | a named derivation policy's parameters ([`policy`]) |
//! | `read_templates` | `read-templates/1` | the read policy's feature templates, which the engine executes ([`read_templates`]) |
//! | `capabilities` | `capabilities/1` | the model's capability library, by content id, and optionally the promotion provenance of its promoted capabilities ([`crate::ModelLibrary`]; `sections/capabilities.rs`) |
//! | `capability_address` | `capability-address/1` | a fitted [`crate::capability_address::CapabilityAddress`] (its JSON form, content id verified; `sections/capability_address.rs`) |
//! | `execution_contracts` | `execution-contracts/1` | the execution contracts of the library's acquired programs, by content id, and their evidence ([`crate::execution_contracts`]; `sections/execution_contracts.rs`) |
//! | `steps` | `steps/1` | distribution steps and their places in the composition's order, with their operators' model data ([`steps`]) |
//! | `clause_read` | `clause-read/1` | experiment: a read that writes each earlier clause and its choice of clause on the graph ([`crate::clause_read`]; `sections/clauses.rs`) |
//! | `selected_read` | `selected-read/1` | experiment: a read that shares out the words of the clauses the graph's selects edges name ([`crate::selected_read`]; `sections/selected.rs`) |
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
pub(crate) mod clauses;
mod composition;
mod dependency;
pub mod exact;
mod execution_contracts;
mod fields;
pub mod interaction;
pub mod mixture;
pub mod model;
pub mod native;
pub mod numeric;
mod occurrences;
pub mod policy;
pub mod read_templates;
pub mod readout_refit;
pub mod readout_rows;
pub(crate) mod selected;
pub mod slots;
pub mod spell;
pub mod steps;
mod steps_copy;
pub mod story_params;
pub mod story_read;
mod write;

pub use dependency::Dependency;
pub use mixture::Mixture;
pub use model::{ModelSections, MODEL_FEATURES};
pub use native::{
    replace_native, unwritten_native, write_native, EntryPoint, NativeModel, ENTRY_POINT,
};
pub use numeric::NumericSection;
pub use policy::ReadPolicySection;
pub use read_templates::{ReadTemplates, ScorerParamNames};
pub use selected::write_selected;
pub use slots::{SlotRead, SlotSection};
pub use spell::SpellSection;
pub use steps::{StepPlace, StepRead, StepSection};
pub use write::{replace, write};

use crate::capability_address::CapabilityAddress;
use crate::compose::SlotRulesConfig;
use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::model_library::ModelLibrary;
use fields::{bad, Out};
use qlm_format::{Checkpoint, Error, Result};
use serde_json::Value;

/// (section name, feature) of every composition section (the model sections are
/// [`MODEL_FEATURES`]).
pub const FEATURES: &[(&str, &str)] = &[
    (crate::occurrence::NAME, crate::occurrence::FEATURE),
    (exact::NAME, "exact-memory/1"),
    (mixture::NAME, "mixture/1"),
    (slots::NAME, "slots/1"),
    (spell::NAME, "spell/1"),
    (numeric::NAME, "numeric-read/2"),
    (policy::NAME, "read-policy/1"),
    (read_templates::NAME, "read-templates/1"),
    (capabilities::NAME, "capabilities/1"),
    (capability_address::NAME, "capability-address/1"),
    (execution_contracts::NAME, "execution-contracts/1"),
    ("graph_calls", "graph-calls/1"),
    (steps::NAME, "steps/1"),
    (COMPOSITION, "composition/1"),
    (crate::clause_read::NAME, crate::clause_read::FEATURE),
    (crate::selected_read::NAME, crate::selected_read::FEATURE),
];

pub(crate) const LEGACY_NUMERIC: &str = "numeric-read/1";
pub(crate) const COMPOSITION: &str = "composition";

/// Format 3 admits an exact memory with log-linear mixture, an occurrence read, and
/// a clause read, and (experiment) a selected read over its edges. The capability library is admitted for an
/// occurrence read that names a program in it, and only then.
/// Checked by
/// [`crate::model::native_config::check_admitted`]; every other section of [`FEATURES`] stays refused.
pub const NATIVE_READS: [&str; 7] = [
    exact::NAME,
    mixture::NAME,
    COMPOSITION,
    crate::occurrence::NAME,
    crate::clause_read::NAME,
    crate::selected_read::NAME,
    capabilities::NAME,
];

/// A stage of the composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionStage {
    Occurrences,
    /// The clause read, over the row of every stage below it.
    Clauses,
    /// The selected read, directly above the clause read, whose edges it reads.
    Selected,
    /// The exact memory, composed by the mixture section's `exact`.
    ExactMemory,
    /// The mixture section's mask terms, in order.
    MaskTerms,
    Slots,
    Spell,
    /// The computation reads above the open vocabulary (the numeric_read section).
    NumericRead,
}

const STAGES: [CompositionStage; 8] = [
    CompositionStage::Occurrences,
    CompositionStage::Clauses,
    CompositionStage::Selected,
    CompositionStage::ExactMemory,
    CompositionStage::MaskTerms,
    CompositionStage::Slots,
    CompositionStage::Spell,
    CompositionStage::NumericRead,
];

impl CompositionStage {
    pub fn name(&self) -> &'static str {
        match self {
            CompositionStage::Occurrences => crate::occurrence::NAME,
            CompositionStage::Clauses => crate::clause_read::NAME,
            CompositionStage::Selected => crate::selected_read::NAME,
            CompositionStage::ExactMemory => "exact_memory",
            CompositionStage::MaskTerms => "mask_terms",
            CompositionStage::Slots => "slots",
            CompositionStage::Spell => "spell",
            CompositionStage::NumericRead => "numeric_read",
        }
    }
    /// The stage of a name.
    pub fn parse(s: &str) -> Result<CompositionStage> {
        STAGES
            .into_iter()
            .find(|x| x.name() == s)
            .ok_or(Error::Format(format!(
                "config.composition: unknown stage {s:?}"
            )))
    }
}

/// The sections of a checkpoint (all optional).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sections {
    pub occurrences: Option<crate::occurrence::Form>,
    pub clauses: Option<crate::clause_read::ClauseRead>,
    pub selected: Option<crate::selected_read::SelectedRead>,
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
    /// Bounded anchored calls, including their ordered operand relationships.
    pub graph_calls: Option<crate::invoke::scoped::language::Declaration>,
    /// Distribution steps and their places in the composition's order (section `steps`).
    pub steps: Vec<StepSection>,
    /// The model sections (parts of the base model, read by [`crate::Model`]).
    pub model: ModelSections,
}

pub(crate) fn library_identity(library: &ModelLibrary) -> Result<String> {
    let bytes = qlm_format::canonical(&capabilities::to_section(library)?)?;
    Ok(qlm_format::sha256_hex(bytes.as_bytes()))
}
impl Sections {
    pub fn is_empty(&self) -> bool {
        *self == Sections::default()
    }

    /// Each section's consistency with the others and with the composition.
    pub fn check(&self) -> Result<()> {
        if let Some(body) = &self.graph_calls {
            if !self.steps.is_empty()
                || !self.composition.is_empty()
                || self.capabilities.is_none()
                || self.capability_address.is_some()
                || self.execution_contracts.is_some()
                || self.read_policy.is_some()
                || self.read_templates.is_some()
                || self.occurrences.is_some()
                || self.clauses.is_some()
                || self.selected.is_some()
                || self.exact.is_some()
                || self.mixture.is_some()
                || self.slots.is_some()
                || self.spell.is_some()
                || self.numeric.is_some()
                || !self.model.is_empty()
                || !body.payload().is_object()
            {
                return bad("graph calls require only the declared capability library and base");
            }
        }
        // Spelling extends the result of the complete base-word chain.
        let stages = match self.composition.as_slice() {
            [words @ .., CompositionStage::Spell] => words,
            words => words,
        };
        let below = match stages {
            [below @ .., CompositionStage::Clauses, CompositionStage::Selected] => below,
            [below @ .., CompositionStage::Clauses] => below,
            all => all,
        };
        if let Some(s) = &self.selected {
            let over = self.clauses.as_ref().is_some_and(|c| {
                c.width == s.width && c.unknown == s.unknown && c.max_tokens <= s.max_tokens
            });
            if s.check(s.width).is_err() || !over {
                return Err(selected::invalid());
            }
        }
        if let Some(r) = &self.clauses {
            r.check(r.width).map_err(|_| clauses::invalid())?;
            let admitted = matches!(
                below,
                [] | [CompositionStage::ExactMemory]
                    | [CompositionStage::Occurrences]
                    | [CompositionStage::ExactMemory, CompositionStage::Occurrences]
            );
            // a form that binds its vocabulary to each prompt changes the rows, which this read's tables do not follow
            let rebound = self.occurrences.as_ref().is_some_and(|f| f.binds());
            if !admitted || rebound || !self.steps.is_empty() {
                return Err(clauses::invalid());
            }
        }
        if let Some(r) = &self.occurrences {
            r.check_self()
                .map_err(|_| crate::occurrence::invalid_policy())?;
            let admitted = match below {
                [CompositionStage::Occurrences] => true,
                [CompositionStage::ExactMemory, CompositionStage::Occurrences] => {
                    r.text() == crate::spell::SENTENCES_1
                }
                _ => false,
            };
            if !admitted || !self.steps.is_empty() || (self.spell.is_some() && r.binds()) {
                return Err(crate::occurrence::invalid_policy());
            }
            if let crate::occurrence::Form::Program(p) = r {
                (p.operation(self.capabilities.as_ref()))
                    .map_err(|e| Error::Format(e.to_string()))?;
            }
        }
        let has = |s: CompositionStage| match s {
            CompositionStage::Occurrences => self.occurrences.is_some(),
            CompositionStage::Clauses => self.clauses.is_some(),
            CompositionStage::Selected => self.selected.is_some(),
            CompositionStage::ExactMemory => self.exact.is_some(),
            CompositionStage::MaskTerms => self
                .mixture
                .as_ref()
                .is_some_and(|m| !m.mask_terms.is_empty()),
            CompositionStage::Slots => self.slots.is_some(),
            CompositionStage::Spell => self.spell.is_some(),
            CompositionStage::NumericRead => self.numeric.is_some(),
        };
        if self.exact.is_some() != self.mixture.as_ref().is_some_and(|m| m.exact.is_some()) {
            return bad(
                "an exact memory section and the mixture's exact composition come together",
            );
        }
        if self
            .mixture
            .as_ref()
            .is_some_and(|m| m.exact.is_none() && m.mask_terms.is_empty())
        {
            return bad("an empty mixture section");
        }
        for s in STAGES {
            let listed = self.composition.iter().filter(|&&x| x == s).count();
            if listed > 1 || (listed == 1) != has(s) {
                return bad(format!(
                    "config.composition lists stage {:?} {listed} time(s); its section is {}",
                    s.name(),
                    if has(s) { "present" } else { "absent" }
                ));
            }
        }
        let spell_at = self
            .composition
            .iter()
            .position(|&s| s == CompositionStage::Spell);
        let above = |s: CompositionStage| s == CompositionStage::NumericRead;
        if let Some(i) = spell_at {
            if self.composition[..i].iter().any(|&s| above(s))
                || self.composition[i + 1..].iter().any(|&s| !above(s))
            {
                return bad(
                    "the spell stage extends the vocabulary: it is the outermost stage (only numeric_read sits above it)",
                );
            }
        } else if self.composition.iter().any(|&s| above(s)) {
            return bad("numeric_read sits above the open vocabulary: it needs the spell stage");
        }
        if self.composition.is_empty()
            && (!self.exact_prefix.is_empty() || self.slot_rules.is_some())
        {
            return bad("the exact prefix and slot rules are part of the composition section");
        }
        if !self.exact_prefix.is_empty() && self.exact.is_none() {
            return bad("an exact prefix without the exact memory");
        }
        if self.slot_rules.is_some() && self.slots.is_none() {
            return bad("slot rules without the slots section");
        }
        if let Some(r) = &self.slot_rules {
            if r.max_versions == 0 {
                return bad(crate::compose::NONPOSITIVE_MAX_VERSIONS);
            }
            if r.label.is_some() && r.label == r.question {
                return bad("slot rules: the label and question tokens must differ");
            }
        }
        if self.read_policy.is_some() && self.numeric.is_none() {
            return bad("a read policy without the numeric read");
        }
        if let Some(p) = &self.read_policy {
            p.check()?;
        }
        if self.read_templates.is_some() && self.read_policy.is_none() {
            return bad("read templates without the read policy's parameters");
        }
        if self
            .capabilities
            .as_ref()
            .is_some_and(ModelLibrary::is_empty)
        {
            return bad("an empty capabilities section");
        }
        if let Some(a) = &self.capability_address {
            let Some(l) = &self.capabilities else {
                return bad("a capability address without the capabilities section");
            };
            if let Some((id, _)) = a.capabilities().find(|(id, _)| l.get(*id).is_none()) {
                return bad(format!(
                    "the capability address names capability {id}, which is not in the capabilities section"
                ));
            }
        }
        if self.execution_contracts.is_some() && self.capabilities.is_none() {
            return bad("execution contracts without the capabilities section");
        }
        if let (Some(c), Some(l)) = (&self.execution_contracts, &self.capabilities) {
            // the contracts were checked against a library: it must be this one
            if let Some(p) = c.top().keys().find(|p| l.get(**p).is_none()) {
                return bad(format!(
                    "execution contracts name program {p}, which is not in the capabilities section"
                ));
            }
        }
        if let Some(n) = &self.numeric {
            n.data
                .end_prior
                .check_total(n.config.post_n)
                .map_err(Error::Format)?;
            for c in &n.config.derive.capabilities {
                if self
                    .capabilities
                    .as_ref()
                    .and_then(|l| l.get(c.id))
                    .is_none()
                {
                    return bad(format!(
                        "numeric_read names capability {} ({}), which is not in the capabilities section",
                        c.id, c.name
                    ));
                }
            }
        }
        if let Err(why) = steps::bindings(
            self.steps
                .iter()
                .map(|s| (s.from.as_str(), s.to.as_str(), s.reads.as_slice())),
            |i, producer, alias| {
                // Only the first operator at this placement receives the
                // stage output. Other operators consume their predecessor.
                self.steps[i].after == *producer
                    && !self.steps[..i].iter().any(|step| step.after == *producer)
                    && !self.steps[i..].iter().any(|step| {
                        step.after == *producer && step.reads.iter().any(|(_, name)| name == alias)
                    })
            },
        ) {
            return bad(why);
        }
        for step in &self.steps {
            let inputs = match &step.read {
                StepRead::Copy(p) => {
                    steps::check_inputs(&step.name, &step.reads, p.position_inputs())
                }
                StepRead::Evidence(p) => {
                    steps::check_inputs(&step.name, &step.reads, p.position_inputs())
                }
            };
            if let Err(why) = inputs {
                return bad(why);
            }

            // a step follows the base model or a stage the composition lists below the open vocabulary
            let below = |at: &StepPlace| match at {
                StepPlace::Stage(a) => (self.composition.iter())
                    .take_while(|&&c| c != CompositionStage::Spell)
                    .any(|c| c == a),
                StepPlace::Base => true,
                StepPlace::End => false,
            };
            // a kept distribution is one below the open vocabulary; the step itself may also stand at the end
            let placed = step.after == StepPlace::End || below(&step.after);
            let reads = step.reads.iter().all(|r| below(&r.0));
            if self.composition.is_empty() || !placed || !reads {
                return bad(format!(
                    "step {:?} follows a stage the composition does not list below the open vocabulary",
                    step.name
                ));
            }
        }
        Ok(())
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

    /// The checkpoint's sections over its V + 1 outcomes (vocabulary and END). Refuses a section
    /// without its feature in `config.requires` and a feature without its section.
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Sections> {
        crate::model::native_config::check_checkpoint(ck)?;
        model::check_features(ck, FEATURES)?;
        let v1 = ck.vocab.len() + 1;
        let get = |n: &str| ck.config(n);
        let capabilities = get(capabilities::NAME)
            .map(capabilities::from_section)
            .transpose()?;
        let execution_contracts = get(execution_contracts::NAME)
            .map(|v| execution_contracts::from_section(v, capabilities.as_ref()))
            .transpose()?;
        let s = Sections {
            occurrences: get(crate::occurrence::NAME)
                .map(|v| {
                    let r = occurrences::from_section(ck, v, v1)?;
                    r.check_vocab(&ck.vocab)
                        .map_err(|_| crate::occurrence::invalid_policy())?;
                    Ok::<_, Error>(r)
                })
                .transpose()?,
            clauses: get(crate::clause_read::NAME)
                .map(|v| clauses::from_section(ck, v))
                .transpose()?,
            selected: get(crate::selected_read::NAME)
                .map(|v| selected::from_section(ck, v))
                .transpose()?,
            exact: get(exact::NAME)
                .map(|v| exact::from_section(ck, v, v1).map(std::sync::Arc::new))
                .transpose()?,
            mixture: get(mixture::NAME)
                .map(|v| mixture::from_section(ck, v, v1))
                .transpose()?,
            slots: get(slots::NAME)
                .map(|v| slots::from_section(ck, v, v1))
                .transpose()?,
            spell: get(spell::NAME)
                .map(|v| spell::from_section(ck, v, v1))
                .transpose()?,
            numeric: get(numeric::NAME)
                .map(|v| numeric::from_section(ck, v, v1, capabilities.as_ref()))
                .transpose()?,
            read_policy: get(policy::NAME)
                .map(|v| policy::from_section(ck, v))
                .transpose()?,
            read_templates: get(read_templates::NAME)
                .map(read_templates::from_section)
                .transpose()?,
            capabilities,
            capability_address: get(capability_address::NAME)
                .map(capability_address::from_section)
                .transpose()?,
            execution_contracts,
            composition: Vec::new(),
            exact_prefix: Vec::new(),
            slot_rules: None,
            graph_calls: get("graph_calls")
                .map(|payload| crate::invoke::scoped::language::Declaration::loaded(payload, ck))
                .transpose()?,
            steps: get(steps::NAME)
                .map(|v| steps::from_section(ck, v))
                .transpose()?
                .unwrap_or_default(),
            model: ModelSections::from_checkpoint(ck)?,
        };
        let mut s = s;
        if let Some(v) = get(COMPOSITION) {
            composition::read(v, v1, &mut s)?;
        }
        s.check()?;
        s.attach_rows(&ck.vocab)?;
        s.attach_slots(ck)?;
        Ok(s)
    }

    /// Give each read that turns a form into an outcome the row index of `vocab` (its words and END), made once through
    /// the one resolver (`Lexicon::of_id`). It is a cache of the frozen model, rebuilt at every load and never saved.
    /// Two rows that resolve to one form are refused.
    /// The row index of `vocab` under these sections' lexicon.
    pub fn rows_for(&self, vocab: &[String]) -> Result<std::sync::Arc<crate::lexical::Rows>> {
        let refused = |e: String| Error::Format(format!("the row index: {e}"));
        let lexicon = crate::lexical::Lexicon::for_sections(vocab, self)
            .map_err(|e| refused(e.to_string()))?;
        let rows = crate::lexical::Rows::of(&lexicon, vocab.len() + 1)
            .map_err(|e| refused(e.to_string()))?;
        Ok(std::sync::Arc::new(rows))
    }

    /// The selected read's slot table, from the checkpoint's own embedding, when one of its predicates needs it: a
    /// cache of the frozen model, never part of the section.
    pub fn attach_slots(&mut self, ck: &Checkpoint) -> Result<()> {
        use crate::selected_read::{needs_slots, Evidence, SlotTable};
        let Some(read) = &mut self.selected else {
            return Ok(());
        };
        let predicates = match read.contribution.as_ref().map(|c| &c.evidence) {
            Some(Evidence::Fitted(f)) => &f.predicates,
            Some(Evidence::Conditional { conditions, .. }) => &conditions.predicates,
            _ => return Ok(()),
        };
        if needs_slots(predicates) {
            let table = SlotTable::of(ck, read.width)
                .map_err(|e| Error::Format(format!("the slot table: {e}")))?;
            read.slots = Some(std::sync::Arc::new(table));
        }
        Ok(())
    }

    pub(crate) fn attach_rows(&mut self, vocab: &[String]) -> Result<()> {
        use crate::occurrence::Form;
        let reads = matches!(self.occurrences, Some(Form::Reuse(_) | Form::Program(_)));
        if !reads && self.clauses.is_none() && self.selected.is_none() {
            return Ok(());
        }
        let rows = self.rows_for(vocab)?;
        match &mut self.occurrences {
            Some(Form::Reuse(r)) => r.rows = rows.clone(),
            Some(Form::Program(p)) => (p.bind(rows.clone(), self.capabilities.as_ref()))
                .map_err(|e| Error::Format(e.to_string()))?,
            Some(Form::Rules(_)) | None => {}
        }
        if let Some(r) = &mut self.clauses {
            r.rows = rows.clone();
        }
        if let Some(r) = &mut self.selected {
            r.rows = rows;
        }
        Ok(())
    }

    /// The provenance of section `name` (`provenance.sections.<name>`), if recorded.
    pub fn provenance<'a>(ck: &'a Checkpoint, name: &str) -> Option<&'a Value> {
        ck.provenance().get("sections").and_then(|s| s.get(name))
    }

    /// Put the sections `new` has in place of this one's; returns the ones that were replaced.
    fn take_replaced(&mut self, new: &Sections) -> Sections {
        let mut old = Sections::default();
        macro_rules! swap {
            ($($($f:ident).+),*) => {$(
                if new.$($f).+.is_some() {
                    old.$($f).+ = std::mem::replace(&mut self.$($f).+, new.$($f).+.clone());
                }
            )*};
        }
        swap!(
            exact,
            mixture,
            slots,
            spell,
            numeric,
            read_policy,
            read_templates,
            capabilities,
            capability_address,
            execution_contracts,
            model.readout,
            model.story_read,
            model.interaction,
            model.story_params,
            model.readout_rows
        );
        if new.graph_calls.is_some() {
            old.graph_calls = std::mem::replace(&mut self.graph_calls, new.graph_calls.clone());
        }
        if !new.steps.is_empty() {
            old.steps = std::mem::replace(&mut self.steps, new.steps.clone());
        }
        if !new.composition.is_empty() {
            let c = |s: &mut Sections, o: &Sections| {
                s.composition = o.composition.clone();
                s.exact_prefix = o.exact_prefix.clone();
                s.slot_rules = o.slot_rules.clone();
            };
            c(&mut old, self);
            c(self, new);
        }
        old
    }

    /// The config sections, their features, and the arrays they add.
    pub(in crate::sections) fn to_parts(
        &self,
        vocab: &[String],
    ) -> Result<(Vec<(&'static str, Value)>, Out)> {
        let mut out = Out::default();
        if let Some(body) = &self.graph_calls {
            crate::invoke::scoped::language::bind(body, vocab, self.capabilities.as_ref())
                .map_err(Error::Format)?;
        }
        let mut secs = Vec::new();
        if let Some(r) = &self.occurrences {
            r.check_vocab(vocab)
                .map_err(|_| crate::occurrence::invalid_policy())?;
            secs.push((
                crate::occurrence::NAME,
                occurrences::to_section(r, &mut out)?,
            ));
        }
        if let Some(r) = &self.clauses {
            let section = clauses::to_section(r, vocab, &mut out)?;
            secs.push((crate::clause_read::NAME, section));
        }
        if let Some(r) = &self.selected {
            secs.push((crate::selected_read::NAME, selected::to_section(r, vocab)?));
        }
        let ms = &self.model;
        if let Some(r) = &ms.readout {
            secs.push((readout_refit::NAME, readout_refit::to_section(r, &mut out)));
        }
        if let Some(r) = &ms.story_read {
            secs.push((story_read::NAME, story_read::to_section(r, &mut out)));
        }
        if let Some(b) = &ms.interaction {
            secs.push((interaction::NAME, interaction::to_section(b, &mut out)));
        }
        if let Some(p) = &ms.story_params {
            secs.push((story_params::NAME, story_params::to_section(p)));
        }
        if let Some(r) = &ms.readout_rows {
            secs.push((readout_rows::NAME, readout_rows::to_section(r, &mut out)));
        }
        if let Some(m) = &self.exact {
            secs.push((exact::NAME, exact::to_section(m, &mut out)));
        }
        if let Some(m) = &self.mixture {
            secs.push((mixture::NAME, mixture::to_section(m, &mut out)));
        }
        if let Some(s) = &self.slots {
            secs.push((slots::NAME, slots::to_section(s, &mut out)));
        }
        if let Some(s) = &self.spell {
            secs.push((spell::NAME, spell::to_section(s, &mut out)));
        }
        if let Some(n) = &self.numeric {
            secs.push((numeric::NAME, numeric::to_section(n, vocab, &mut out)));
        }
        if let Some(p) = &self.read_policy {
            secs.push((policy::NAME, policy::to_section(p, &mut out)));
        }
        if let Some(t) = &self.read_templates {
            secs.push((read_templates::NAME, read_templates::to_section(t)?));
        }
        if let Some(l) = &self.capabilities {
            secs.push((capabilities::NAME, capabilities::to_section(l)?));
        }
        if let Some(a) = &self.capability_address {
            secs.push((capability_address::NAME, capability_address::to_section(a)));
        }
        if let Some(c) = &self.execution_contracts {
            secs.push((
                execution_contracts::NAME,
                execution_contracts::to_section(c),
            ));
        }
        if !self.steps.is_empty() {
            secs.push((steps::NAME, steps::to_section(&self.steps, &mut out)));
        }
        if let Some(body) = &self.graph_calls {
            secs.push(("graph_calls", body.payload().clone()));
        }
        if !self.composition.is_empty() {
            secs.push((COMPOSITION, composition::write(self)));
        }
        Ok((secs, out))
    }
}

fn feature_of(name: &str) -> &'static str {
    FEATURES
        .iter()
        .chain(MODEL_FEATURES)
        .find(|(n, _)| *n == name)
        .map(|(_, f)| *f)
        .unwrap_or_default()
}
