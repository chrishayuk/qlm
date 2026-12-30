//! Which model data scored a step: every scorer says it ([`super::Scorer::identity`], no default).

use qlm_program::capability::Id;

/// Which policy scored a read, stated, never defaulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyIdentity {
    /// Model data, by its own content id: the model's `read_policy` section, or a fitted capability address table
    /// (`CapabilityAddress::content_id`).
    Section(Id),
    /// A caller's policy (a Python callable, a test policy, parameters given directly): not model data, so a read
    /// under it is untracked.
    Caller,
    /// Derivations read back from the graph. The graph records the Results, not the policy that scored them; S2.2e's
    /// decision record carries the policy.
    NotRecorded,
    /// Nothing is scored: the transform offers one fixed next step (a declared distribution-step chain).
    Fixed,
}

impl PolicyIdentity {
    /// The model data's content id, when there is one.
    pub fn content_id(&self) -> Option<Id> {
        match self {
            PolicyIdentity::Section(id) => Some(*id),
            PolicyIdentity::Caller | PolicyIdentity::NotRecorded | PolicyIdentity::Fixed => None,
        }
    }

    /// The kind, as a name (Python's `Derivations.policy_kind`).
    pub fn kind(&self) -> &'static str {
        match self {
            PolicyIdentity::Section(_) => Self::SECTION,
            PolicyIdentity::Caller => Self::CALLER,
            PolicyIdentity::NotRecorded => Self::NOT_RECORDED,
            PolicyIdentity::Fixed => Self::FIXED,
        }
    }
    pub const SECTION: &'static str = "section";
    pub const CALLER: &'static str = "caller";
    pub const NOT_RECORDED: &'static str = "not_recorded";
    pub const FIXED: &'static str = "fixed";
}
