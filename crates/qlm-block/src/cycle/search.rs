//! How the one driver searches ([`Search`]): declared policy data, so families that search differently share the driver
//! ("unification does not mean uniformity"; T1.2c). Only the named searches exist ([`Search::PROPOSAL`],
//! [`Search::EXHAUSTIVE`]): the fields are the crate's, so no undefined combination runs. Each has a content id, so a
//! read that names its search names exactly what ran.

use super::types::{CycleTypes, Partial};
use crate::cycle::template::Hasher;
use qlm_program::capability::Id;
use qlm_wgraph::Graph;

/// What [`Search::content_id`] hashes, and how: change it when the meaning of a field changes.
pub const SEARCH_SEMANTICS: &str =
    "qlm.cycle.search/1: cut, score, dedup, state, as their declared order";

/// Where the beam cuts at each depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// At most `beam` proposals are applied, best first; every continued child extends.
    Applied,
    /// Every proposal is applied, in enumeration order; the best `beam` continued children (by their score) are the
    /// parents the next depth extends.
    Parents,
}

/// When a step is scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepScore {
    /// At proposal: each transform's log-probability, plus its kind's prior, renormalised over the union of a
    /// derivation's proposals; a derivation's score is the sum over its steps.
    Proposal,
    /// After execution: the transform scores the children applied at a depth, all at once
    /// ([`super::Transform::score_applied`]), and a child's score is that raw score. Needs exactly one transform.
    Executed,
}

/// Which applied derivations are kept apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dedup {
    /// Candidates with one template id: the first in order is kept.
    Template,
    /// Every candidate is kept.
    None,
}

/// What a step whose graph write failed (a state budget, a type) does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnStateRefusal {
    /// The application is refused and counted; the cycle goes on (its region was discarded).
    Refuse,
    /// The cycle fails ([`SearchError::StateWrite`]): no derivation is silently dropped.
    Fail,
}

/// How the one driver searches. Construct one of the named searches; the fields are read through the accessors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Search {
    pub(crate) cut: Cut,
    pub(crate) score: StepScore,
    pub(crate) dedup: Dedup,
    pub(crate) state: OnStateRefusal,
}

impl Search {
    /// Proposals scored and beamed before application, deduplicated by template, a failed write refused: the cycle's
    /// search since it was built (invocation, effects, dense maps, the step chain).
    pub const PROPOSAL: Search = Search {
        cut: Cut::Applied,
        score: StepScore::Proposal,
        dedup: Dedup::Template,
        state: OnStateRefusal::Refuse,
    };
    /// Every proposal applied, scored after execution, the best `beam` extended, nothing deduplicated, a failed write
    /// fatal: the numeric read's derivations.
    pub const EXHAUSTIVE: Search = Search {
        cut: Cut::Parents,
        score: StepScore::Executed,
        dedup: Dedup::None,
        state: OnStateRefusal::Fail,
    };

    pub fn cut(&self) -> Cut {
        self.cut
    }
    pub fn score(&self) -> StepScore {
        self.score
    }
    pub fn dedup(&self) -> Dedup {
        self.dedup
    }
    pub fn on_state_refusal(&self) -> OnStateRefusal {
        self.state
    }

    /// The search's content id ([`SEARCH_SEMANTICS`]).
    pub fn content_id(&self) -> Id {
        let mut h = Hasher::new(SEARCH_SEMANTICS);
        h.n(self.cut as u64);
        h.n(self.score as u64);
        h.n(self.dedup as u64);
        h.n(self.state as u64);
        h.finish()
    }
}

/// Scores the derivations a depth applied, after their execution: the hook of [`StepScore::Executed`] (the numeric
/// read's derivation policy). Stateful: it is called once per depth, in order.
pub trait AppliedScorer {
    fn score(
        &mut self,
        g: &Graph,
        t: &CycleTypes,
        children: &[&Partial],
    ) -> Result<Vec<f64>, String>;
}

/// What the driver itself refuses (typed; reported at the cycle's boundary as its message).
#[derive(Clone, Debug, PartialEq)]
pub enum SearchError {
    /// A beam of 0 under [`Cut::Applied`] would apply nothing.
    BeamZero,
    /// [`StepScore::Executed`] needs exactly one transform.
    Transforms(usize),
    /// The executed scorer gave `got` scores for `children` children.
    ScoreCount { got: usize, children: usize },
    /// The executed scorer gave a score that is not finite (NaN or infinite) to child `child` of its call.
    NotFinite { child: usize, score: f64 },
    /// A step's graph write failed under [`OnStateRefusal::Fail`].
    StateWrite(String),
}

impl std::fmt::Display for SearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SearchError::BeamZero => write!(f, "a beam of 0 (nothing would be applied)"),
            SearchError::Transforms(n) => {
                write!(
                    f,
                    "scoring after execution needs exactly one transform, not {n}"
                )
            }
            SearchError::ScoreCount { got, children } => {
                write!(f, "the transform gave {got} scores for {children} children")
            }
            SearchError::NotFinite { child, score } => {
                write!(
                    f,
                    "the transform gave child {child} the score {score}, which is not finite"
                )
            }
            SearchError::StateWrite(e) => write!(f, "a step's graph write failed: {e}"),
        }
    }
}

impl From<SearchError> for String {
    fn from(e: SearchError) -> String {
        e.to_string()
    }
}
