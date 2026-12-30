//! **Sections**: what a model has above its base, as a composed session runs it. Each is optional: the exact memory with
//! its mixture and mask terms, the slot memory, the open vocabulary, the numeric read with its policy and templates, the
//! acquired reads, the programs with their address and contracts, the distribution steps, the graph calls, and the order
//! in which the stages compose.
//!
//! [`crate::saved`] writes them to a model's graph and reads them back. [`crate::compose::Composition::from_sections`]
//! makes the composition that runs them. [`names`] holds what each is called and which meaning the engine gives it.
//!
//! The capability library and the capability address are no stages: the numeric read names its programs by id, and a
//! composed session writes one Capability node for each into its document graph.
mod check;
mod mixture;
pub mod names;
mod numeric;
mod policy;
mod read_templates;
mod slots;
mod spell;
mod stage;
pub(crate) mod steps;

pub use mixture::Mixture;
pub use names::{COMPOSITION, MEANINGS};
pub use numeric::NumericSection;
pub use policy::{Parameter, ReadPolicySection};
pub use read_templates::{ReadTemplates, ScorerParamNames};
pub use slots::{SlotRead, SlotSection};
pub use spell::SpellSection;
pub use stage::CompositionStage;
use stage::STAGES;
pub use steps::{StepPlace, StepRead, StepSection};

use crate::capability_address::CapabilityAddress;
use crate::compose::SlotRulesConfig;
use crate::exact::ExactMemory;
use crate::execution_contracts::ExecutionContracts;
use crate::model_library::ModelLibrary;

/// Why sections do not make a model.
pub type Result<T, E = String> = std::result::Result<T, E>;

fn bad<T>(why: impl Into<String>) -> Result<T> {
    Err(why.into())
}

/// What a model has above its base (all optional).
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
}

impl Sections {
    pub fn is_empty(&self) -> bool {
        *self == Sections::default()
    }

    /// The model's capability library as it is executed: held to the model's execution contracts when it
    /// has them (every capability it offers then runs under its contract, and one without a contract is refused),
    /// unchanged otherwise. This is the library to give the cycle, `invoke` or a derivation; `capabilities` alone
    /// is what was saved.
    pub fn library(&self) -> std::result::Result<Option<ModelLibrary>, String> {
        let Some(l) = &self.capabilities else {
            return Ok(None);
        };
        match &self.execution_contracts {
            Some(c) => l.clone().with_execution_contracts(c.clone()).map(Some),
            None => Ok(Some(l.clone())),
        }
    }

    /// The row index of `vocab` under these sections' lexicon.
    pub fn rows_for(&self, vocab: &[String]) -> Result<std::sync::Arc<crate::lexical::Rows>> {
        let refused = |e: String| format!("the row index: {e}");
        let lexicon = crate::lexical::Lexicon::for_sections(vocab, self)
            .map_err(|e| refused(e.to_string()))?;
        let rows = crate::lexical::Rows::of(&lexicon, vocab.len() + 1)
            .map_err(|e| refused(e.to_string()))?;
        Ok(std::sync::Arc::new(rows))
    }

    /// The selected read's slot table, from the model's own input embedding, when one of its predicates needs it: a
    /// cache of the frozen model, never part of the section.
    pub fn attach_slots(&mut self, embed: &crate::Embeddings) -> Result<()> {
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
            let table =
                SlotTable::of(embed, read.width).map_err(|e| format!("the slot table: {e}"))?;
            read.slots = Some(std::sync::Arc::new(table));
        }
        Ok(())
    }

    /// Give each read that turns a form into an outcome the row index of `vocab` (its words and END), made once through
    /// the one resolver (`Lexicon::of_id`). It is a cache of the frozen model, rebuilt at every load and never saved.
    /// Two rows that resolve to one form are refused.
    pub(crate) fn attach_rows(&mut self, vocab: &[String]) -> Result<()> {
        use crate::occurrence::Form;
        let reads = matches!(self.occurrences, Some(Form::Reuse(_) | Form::Program(_)));
        if !reads && self.clauses.is_none() && self.selected.is_none() {
            return Ok(());
        }
        let rows = self.rows_for(vocab)?;
        match &mut self.occurrences {
            Some(Form::Reuse(r)) => r.rows = rows.clone(),
            Some(Form::Program(p)) => {
                (p.bind(rows.clone(), self.capabilities.as_ref())).map_err(|e| e.to_string())?
            }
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
}
