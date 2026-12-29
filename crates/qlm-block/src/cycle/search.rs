//! How the one driver searches ([`Search`]): declared policy data, so families that search differently share the driver
//! ("unification does not mean uniformity"; T1.2c). Only the named searches exist ([`Search::PROPOSAL`],
//! [`Search::EXHAUSTIVE`]): the fields are the crate's, so no undefined combination runs. A search's content id names its
//! strategy; [`CycleConfig::content_id`] names the strategy with every bound of the cycle. Neither names the
//! transforms, their operations or the inputs: a caller that names a whole run hashes those with it (the numeric
//! read's derivations do, `quantity::derive_cycle::derivation_id`).

use super::types::{CycleConfig, StepBounds};
use crate::cycle::template::Hasher;
use crate::invoke::Bindings;
use qlm_program::capability::Id;

/// What [`Search::content_id`] hashes, and how: change it when the meaning of a field changes.
pub const SEARCH_SEMANTICS: &str =
    "qlm.cycle.search/2: cut, score, dedup, state, each by its stated code";

/// What [`CycleConfig::content_id`] hashes: change it when a field is added or its meaning changes.
pub const CYCLE_CONFIG_SEMANTICS: &str = "qlm.cycle.config/1: search id; max_steps, beam, max_branches, \
     max_rejected_nodes; max_expansions, max_work, kind_log_prior by kind; the step's region; invoke top_caps, \
     max_operands, max_bindings, bindings code; effect top_effects, max_bindings, max_versions, store_bits, work, \
     region; dense top_maps, max_operands";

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
    /// After execution: the transform's scorer ([`super::Scorer`]) scores the children applied at a depth, all at
    /// once, and a child's score is that raw score. Needs exactly one transform.
    Executed,
}

impl StepScore {
    /// Its name, as messages say it.
    pub fn name(&self) -> &'static str {
        match self {
            StepScore::Proposal => "at proposal",
            StepScore::Executed => "after execution",
        }
    }
    /// What one score is for.
    pub fn item(&self) -> &'static str {
        match self {
            StepScore::Proposal => "op",
            StepScore::Executed => "child",
        }
    }
    /// What the scores are for.
    pub fn items(&self) -> &'static str {
        match self {
            StepScore::Proposal => "ops",
            StepScore::Executed => "children",
        }
    }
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

impl Cut {
    /// Stated code, hashed into [`Search::content_id`] (never the variant's position).
    pub const fn code(self) -> u64 {
        match self {
            Cut::Applied => 0,
            Cut::Parents => 1,
        }
    }
}
impl StepScore {
    /// Stated code, hashed into [`Search::content_id`].
    pub const fn code(self) -> u64 {
        match self {
            StepScore::Proposal => 0,
            StepScore::Executed => 1,
        }
    }
}
impl Dedup {
    /// Stated code, hashed into [`Search::content_id`].
    pub const fn code(self) -> u64 {
        match self {
            Dedup::Template => 0,
            Dedup::None => 1,
        }
    }
}
impl OnStateRefusal {
    /// Stated code, hashed into [`Search::content_id`].
    pub const fn code(self) -> u64 {
        match self {
            OnStateRefusal::Refuse => 0,
            OnStateRefusal::Fail => 1,
        }
    }
}

/// Stated code of a binding mode, hashed into [`CycleConfig::content_id`].
const fn bindings_code(b: Bindings) -> u64 {
    match b {
        Bindings::Distinct => 0,
        Bindings::WithRepetition => 1,
    }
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

    /// The search's content id ([`SEARCH_SEMANTICS`]): its strategy only. What a run names is its configuration's
    /// id ([`CycleConfig::content_id`]), which adds every bound.
    pub fn content_id(&self) -> Id {
        let mut h = Hasher::new(SEARCH_SEMANTICS);
        h.n(self.cut.code());
        h.n(self.score.code());
        h.n(self.dedup.code());
        h.n(self.state.code());
        h.finish()
    }
}

impl CycleConfig {
    /// The configuration's content id ([`CYCLE_CONFIG_SEMANTICS`]): the search and every bound, so two configurations
    /// that differ in any field (a beam of 3 and of 5) have different ids. It does not name the transforms or inputs.
    pub fn content_id(&self) -> Id {
        let mut h = Hasher::new(CYCLE_CONFIG_SEMANTICS);
        h.id(self.search.content_id());
        for n in [
            self.max_steps,
            self.beam,
            self.max_branches,
            self.max_rejected_nodes,
        ] {
            h.n(n as u64);
        }
        for k in 0..3 {
            h.n(self.max_expansions[k]);
            h.n(self.max_work[k]);
            h.f64(self.kind_log_prior[k]);
        }
        hash_step(&mut h, &self.step);
        h.finish()
    }
}

fn hash_budgets(h: &mut Hasher, b: &crate::state::StateBudgets) {
    h.n(b.max_nodes as u64);
    h.n(b.max_edges as u64);
    h.n(b.max_dense_values as u64);
}

fn hash_step(h: &mut Hasher, s: &StepBounds) {
    hash_budgets(h, &s.region);
    let i = &s.invoke;
    for n in [i.top_caps, i.max_operands, i.max_bindings] {
        h.n(n as u64);
    }
    h.n(bindings_code(i.bindings));
    let e = &s.effect;
    for n in [e.top_effects, e.max_bindings, e.max_versions] {
        h.n(n as u64);
    }
    h.n(e.store_bits);
    h.n(e.work);
    hash_budgets(h, &e.region);
    h.n(s.dense.top_maps as u64);
    h.n(s.dense.max_operands as u64);
}

/// What the driver itself refuses (typed; reported at the cycle's boundary as its message).
#[derive(Clone, Debug, PartialEq)]
pub enum SearchError {
    /// A beam of 0 under [`Cut::Applied`] would apply nothing.
    BeamZero,
    /// [`StepScore::Executed`] needs exactly one transform.
    Transforms(usize),
    /// A transform's scorer scores at another time than the search does ([`super::Scorer::when`]).
    ScorerWhen {
        kind: &'static str,
        scores: StepScore,
        search: StepScore,
    },
    /// A scorer refused, or gave scores the contract refuses ([`super::ScorerError`]).
    Scorer(super::ScorerError),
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
            SearchError::ScorerWhen {
                kind,
                scores,
                search,
            } => write!(
                f,
                "the {kind} transform's scorer scores {}, the search {}",
                scores.name(),
                search.name()
            ),
            SearchError::Scorer(e) => write!(f, "{e}"),
            SearchError::StateWrite(e) => write!(f, "a step's graph write failed: {e}"),
        }
    }
}

impl From<SearchError> for String {
    fn from(e: SearchError) -> String {
        e.to_string()
    }
}
