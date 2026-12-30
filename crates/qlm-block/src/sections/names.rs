//! The names of a model's sections, and the engine's versioned name for what each one means.
pub const EXACT_MEMORY: &str = "exact_memory";
pub const MIXTURE: &str = "mixture";
pub const SLOTS: &str = "slots";
pub const SPELL: &str = "spell";
pub const NUMERIC_READ: &str = "numeric_read";
pub const READ_POLICY: &str = "read_policy";
pub const READ_TEMPLATES: &str = "read_templates";
pub const CAPABILITIES: &str = "capabilities";
pub const CAPABILITY_ADDRESS: &str = "capability_address";
pub const EXECUTION_CONTRACTS: &str = "execution_contracts";
pub const GRAPH_CALLS: &str = "graph_calls";
pub const STEPS: &str = "steps";
/// The order of the stages.
pub const COMPOSITION: &str = "composition";
/// The mixture's mask terms, a stage of their own.
pub(super) const MASK_TERMS: &str = "mask_terms";

/// What the engine means by each section, by name. An operation that can answer otherwise takes a new one.
pub const MEANINGS: &[(&str, &str)] = &[
    (crate::occurrence::NAME, crate::occurrence::FEATURE),
    (EXACT_MEMORY, "exact-memory/1"),
    (MIXTURE, "mixture/1"),
    (SLOTS, "slots/1"),
    (SPELL, "spell/1"),
    (NUMERIC_READ, "numeric-read/2"),
    (READ_POLICY, "read-policy/1"),
    (READ_TEMPLATES, "read-templates/1"),
    (CAPABILITIES, "capabilities/1"),
    (CAPABILITY_ADDRESS, "capability-address/1"),
    (EXECUTION_CONTRACTS, "execution-contracts/1"),
    (GRAPH_CALLS, "graph-calls/1"),
    (STEPS, "steps/1"),
    (COMPOSITION, "composition/1"),
    (crate::clause_read::NAME, crate::clause_read::FEATURE),
    (crate::selected_read::NAME, crate::selected_read::FEATURE),
];
