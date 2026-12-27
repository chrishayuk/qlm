//! What a session's steps have cost and may cost: the running costs, the allowance and the per-application limits.

use super::*;

/// What the steps of a session have cost so far. `work` is logical (multiply-adds, as the cycle charged it).
/// The two physical figures are **declared bounds, not measurements**: the sum of the nodes the operators said
/// they would at most traverse, and the largest number of temporary values one said it would at most hold. Each
/// application's own count is checked against its bound inside the step ([`crate::cycle::Output::counted`]) and
/// a count above the bound refuses the step, so these are upper limits on what was counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepCosts {
    pub applications: u64,
    pub work: u64,
    pub nodes_read_bound: u64,
    pub held_bound_peak: u64,
}

impl StepCosts {
    /// Admission for a distribution operator, whether reading a row or
    /// settling a word. Limits are per operator. Only committed costs
    /// accumulate across requests.
    pub(in crate::compose) fn admit(
        &mut self,
        g: &Graph,
        name: &str,
        op: &dyn Operator,
        limits: StepLimits,
    ) -> Result<(), String> {
        let p = op.physical(g);
        if self.reserve(limits, p) {
            return Ok(());
        }
        Err(format!(
            "step '{name}' would read {} nodes and hold {} values; the session allows {} and {}",
            p.nodes_read, p.held, limits.max_nodes_read, limits.max_held
        ))
    }

    /// An edit can span multiple effects. The session gives us its
    /// absolute read ceiling. Held scratch is a peak across effects.
    pub(crate) fn reserve_within(
        &mut self,
        mut ceiling: StepLimits,
        p: crate::cycle::Physical,
    ) -> bool {
        let Some(left) = ceiling.max_nodes_read.checked_sub(self.nodes_read_bound) else {
            return false;
        };
        ceiling.max_nodes_read = left;
        self.reserve(ceiling, p)
    }

    /// Reserve physical capacity before an application. A refused reservation
    /// charges nothing. Logical work is accounted when it actually runs.
    pub(crate) fn reserve(&mut self, limits: StepLimits, p: crate::cycle::Physical) -> bool {
        if p.nodes_read > limits.max_nodes_read || p.held > limits.max_held {
            return false;
        }
        let Some(total) = self.nodes_read_bound.checked_add(p.nodes_read) else {
            return false;
        };
        self.nodes_read_bound = total;
        self.held_bound_peak = self.held_bound_peak.max(p.held);
        true
    }
}

/// The coefficients from which a composed session sets each application's physical limits
/// ([`StepLimits`]): nodes read per document token, and values held per token, per value of the position's
/// rows and per value of the distribution's width. A caller's budget, never a hidden constant: a session
/// starts at the allowance its placed reads need ([`needed`]), reports it ([`crate::compose::ComposedSession::allowance`])
/// and takes another ([`crate::compose::ComposedSession::with_allowance`]). A larger allowance admits longer documents; it changes no
/// value computed for a document the smaller one admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepAllowance {
    /// Nodes read per token by the steps at a word start (every Token, a slot read's Entity nodes).
    pub nodes_per_token: u64,
    /// Nodes read per token by the steps inside a spelled word and the numeric read.
    pub nodes_per_token_in_word: u64,
    /// Values held per document token.
    pub held_per_token: u64,
    /// Values held per value of the position's rows (and the distributions steps keep by name).
    pub held_per_row_value: u64,
    /// Values held per value of the distribution's width.
    pub held_per_width: u64,
}

impl StepAllowance {
    /// The allowance every composed session had before it was a caller's choice (14 Dec 2026): 3 nodes per token
    /// at a word start (2 inside a word), and 8 values per token, 4 per row value and 8 per width value held.
    pub const STANDARD: StepAllowance = StepAllowance {
        nodes_per_token: 3,
        nodes_per_token_in_word: 2,
        held_per_token: 8,
        held_per_row_value: 4,
        held_per_width: 8,
    };
}

impl StepAllowance {
    /// Each coefficient the larger of the two.
    pub fn max(self, other: StepAllowance) -> StepAllowance {
        StepAllowance {
            nodes_per_token: self.nodes_per_token.max(other.nodes_per_token),
            nodes_per_token_in_word: self
                .nodes_per_token_in_word
                .max(other.nodes_per_token_in_word),
            held_per_token: self.held_per_token.max(other.held_per_token),
            held_per_row_value: self.held_per_row_value.max(other.held_per_row_value),
            held_per_width: self.held_per_width.max(other.held_per_width),
        }
    }
}

/// Combine the placed operators with a candidate whose output is excluded from the parent row.
pub(in crate::compose) fn needed(
    order: &[PlacedStep],
    candidate: Option<&dyn Operator>,
) -> StepAllowance {
    let mut total = StepAllowance::STANDARD;
    let mut growth = 0;
    for op in order.iter().map(|s| s.op.operator()).chain(candidate) {
        let (read, added) = op.requirements();
        total = total.max(read);
        growth += added;
    }
    total.nodes_per_token += growth;
    total
}

/// What a run of steps may spend, where it is charged, and where it says what it found already on the graph.
pub(crate) struct Account<'a> {
    pub limits: StepLimits,
    pub costs: &'a mut StepCosts,
    pub cancel: &'a dyn Fn() -> bool,
    pub prepared: &'a mut Prepared,
}

/// What preparing the steps' reads did to the occurrence relation the graph keeps ([`qlm_wgraph::Graph::prepare_runs`]):
/// a count, charged nowhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prepared {
    /// Times the relation was projected again and written.
    pub written: u64,
    /// Times it was found sufficient as it stood.
    pub kept: u64,
}

/// The physical limits of one application: set by the session from its document's token budget and width.
#[derive(Clone, Copy, Debug)]
pub struct StepLimits {
    pub max_nodes_read: u64,
    pub max_held: u64,
}
