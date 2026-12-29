//! **A declared path.** Where a walk starts, the relations it follows in order with the way each is followed, and
//! the tests a reached node must all pass: each of what its own steps reach, against what another path reaches or,
//! with no other path, against nothing at all (whether they reach anything). The tests are a conjunction and
//! nothing more: there is no union, no difference and no test inside a test. The relation names are data and so is
//! their order: a new combination of relations is a new declaration, never a new variant here. A path reaches a
//! set of nodes; a node reached along several routes is reached once (rule 4), and several targets along one
//! relation are several nodes reached (rule 3), not an error. The walk itself is the graph's
//! ([`crate::reads::path::reached`]): there is no walker here.
use super::Undeclarable;
use serde::{Deserialize, Serialize};

pub use crate::reads::path::{Times, Way};

/// How the graph's two words for a step are spelled in a declaration. They are the graph's own types: the walk
/// that follows them is the graph's.
#[derive(Serialize, Deserialize)]
#[serde(remote = "Way", rename_all = "snake_case")]
enum WaySpelling {
    Out,
    In,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Times", rename_all = "snake_case")]
enum TimesSpelling {
    Once,
    Any,
}

/// One relation followed one way: from an edge's source to its target (`out`) or back (`in`), once or one or
/// more times (`any`: every node the relation leads to, however far).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub relation: String,
    #[serde(with = "WaySpelling")]
    pub way: Way,
    #[serde(with = "TimesSpelling")]
    pub times: Times,
}

/// Where a walk starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The node the feature is evaluated for.
    Subject,
    /// The latest Token before the pending position.
    Latest,
    /// The occurrence a measure is read at.
    Picked,
    /// The open sentence: the Sentence the pending position is in ([`crate::state::Graph::open_sentence`]).
    Open,
}

/// Whether a kept node's own walk must reach something the other path reaches, or must reach none of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum When {
    Meets,
    Misses,
}

/// One test: a reached node is kept by what `steps` reach from it (none: the node itself) against what `of`
/// reaches. Both walks reach nodes, so the comparison is between identities, never between values. With no
/// `of` it asks whether the steps reach anything (`meets`) or nothing (`misses`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keep {
    pub steps: Vec<Step>,
    pub when: When,
    pub of: Option<Box<Path>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Path {
    pub from: Origin,
    pub steps: Vec<Step>,
    /// Every test a reached node must pass. Their order is part of the declaration's spelling: the nodes kept
    /// do not depend on it, and two orders are two declarations.
    pub keep: Vec<Keep>,
}

/// Where a declaration puts a path, which decides the origins it may name.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Site {
    Reach,
    Measure,
}

impl Step {
    fn new(relation: &str, way: Way, times: Times) -> Self {
        Step {
            relation: relation.into(),
            way,
            times,
        }
    }

    pub fn out(relation: &str) -> Self {
        Step::new(relation, Way::Out, Times::Once)
    }

    pub fn back(relation: &str) -> Self {
        Step::new(relation, Way::In, Times::Once)
    }

    /// The same relation followed the other way: from what this step reaches back to where it started.
    pub(super) fn reversed(&self) -> Self {
        let way = match self.way {
            Way::Out => Way::In,
            Way::In => Way::Out,
        };
        Step::new(&self.relation, way, self.times)
    }

    /// The step as the graph's walk takes it.
    pub(super) fn walked(&self) -> crate::reads::path::Step<'_> {
        crate::reads::path::Step {
            relation: &self.relation,
            way: self.way,
            times: self.times,
        }
    }

    /// The same step followed one or more times.
    pub fn any(mut self) -> Self {
        self.times = Times::Any;
        self
    }
}

impl Keep {
    /// Whether the nodes it keeps are the same for every subject and every picked occurrence of one position.
    pub(super) fn fixed(&self) -> bool {
        (self.of.as_ref()).is_some_and(|of| matches!(of.from, Origin::Latest | Origin::Open))
    }

    /// How many steps it follows: its own and its other path's.
    pub(super) fn size(&self) -> usize {
        self.steps.len() + self.of.as_ref().map_or(0, |of| of.steps.len())
    }
}

impl Path {
    pub fn new(from: Origin, steps: Vec<Step>) -> Self {
        Path {
            from,
            steps,
            keep: vec![],
        }
    }

    /// The path keeping, as well, only the nodes whose `steps` reach, or do not reach, something `of` reaches.
    pub fn keeping(mut self, steps: Vec<Step>, when: When, of: Path) -> Self {
        self.keep.push(Keep {
            steps,
            when,
            of: Some(Box::new(of)),
        });
        self
    }

    /// The path keeping, as well, only the nodes whose `steps` reach anything, or nothing.
    pub fn keeping_where(mut self, steps: Vec<Step>, when: When) -> Self {
        let of = None;
        self.keep.push(Keep { steps, when, of });
        self
    }

    fn others(&self) -> impl Iterator<Item = &Path> {
        self.keep.iter().filter_map(|k| k.of.as_deref())
    }

    /// Every step it follows: its own, its tests' and their other paths'.
    pub fn all_steps(&self) -> impl Iterator<Item = &Step> {
        let of_tests = self.keep.iter().map(|k| k.steps.iter());
        let of_others = self.others().map(|p| p.steps.iter());
        (self.steps.iter())
            .chain(of_tests.flatten())
            .chain(of_others.flatten())
    }

    /// How many steps that is: what one evaluation is charged by.
    pub fn size(&self) -> usize {
        self.all_steps().count()
    }

    fn starts(&self, origin: Origin) -> bool {
        self.from == origin || self.others().any(|p| p.from == origin)
    }

    /// Whether it says anything about the subject.
    pub fn of_subject(&self) -> bool {
        self.starts(Origin::Subject)
    }

    /// Whether it is the same for every subject and every picked occurrence of one position.
    pub fn fixed(&self) -> bool {
        !self.starts(Origin::Subject) && !self.starts(Origin::Picked)
    }

    pub(super) fn check(&self, site: Site) -> Result<(), Undeclarable> {
        let hollow = |p: &Path| p.steps.is_empty() || !p.keep.is_empty();
        // a test with no other path asks whether its steps reach anything, so it has steps
        let asks_nothing = |k: &Keep| k.of.is_none() && k.steps.is_empty();
        if self.steps.is_empty() || self.others().any(hollow) || self.keep.iter().any(asks_nothing)
        {
            return Err(Undeclarable::Path);
        }
        let repeated = |(i, k): (usize, &Keep)| self.keep[..i].contains(k);
        if self.keep.iter().enumerate().any(repeated) {
            return Err(Undeclarable::Test);
        }
        if self.all_steps().any(|s| s.relation.is_empty()) {
            return Err(Undeclarable::Relation);
        }
        // a measure is read at the picked occurrence; nothing is picked where a reach starts
        let placed = match site {
            Site::Reach => !self.starts(Origin::Picked),
            Site::Measure => self.from == Origin::Picked,
        };
        placed.then_some(()).ok_or(Undeclarable::Origin)
    }
}
