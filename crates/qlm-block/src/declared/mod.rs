//! **Declared features.** What a read may look at, as model data: a feature says which occurrences it reaches from
//! its anchor, how they become one quantity, and which supplied transform shapes it. One evaluator ([`Frame`])
//! serves every feature; it has no branch for a read or for a named feature. A scorer and a gate are lists of
//! weighted features (the weights are fitted; the declarations are supplied or, later, acquired).
//!
//! The vocabulary is closed and names no linguistic unit and no task. Relations are named in the declaration and
//! read from the working graph. A `relation` gives what an occurrence is an occurrence of: its target is a Form
//! node ([`qlm_wgraph::Graph::token_form`]), and candidates are such nodes. Anything else a feature follows is a
//! [`Path`]: relations in order, each with the way it is followed, so that what one read wrote another reads by
//! declaring it (a declaration that follows the graph's sentence membership reads sentences; nothing here knows
//! that). Two limits, each a stated restriction and not a default: a picked occurrence is a Token of the
//! document, and the only match relation is the prepared one ([`qlm_wgraph::occurrence::MATCH`]).
//!
//! **No stacking.** A feature reads the graph and engine inputs only, never a scorer's or a gate's output. A
//! product has two factors and neither is a product: there is no expression language.
mod frame;
mod path;
mod walk;

pub use frame::{Frame, Group, Longest, Subject};
pub use path::{Keep, Origin, Path, Step, Times, Way, When};

use path::Site;

use serde::{Deserialize, Serialize};

/// A lookup keyed by one node, with no computation over the graph. Supplied by the engine, declared by the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineInput {
    /// The candidate's surprise in the statistics text (a checkpoint array), in nats.
    Rarity,
    /// The base distribution's log-probability of the candidate at this position.
    Base,
    /// The base's log-odds that the next outcome is a candidate. Known only once the candidates are: a gate may
    /// read it, a scorer may not.
    NativeOdds,
}

/// Which occurrences a feature reaches.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Reach {
    /// From a candidate: the Tokens that `relation` links to it.
    Uses { relation: String },
    /// From the pending position: every Token that has a `relation` edge.
    Linked { relation: String },
    /// From the pending position: the Tokens since the last boundary of the text's structure.
    Segment,
    /// The nodes a declared path reaches.
    Path(Path),
}

/// Which one of the reached occurrences is measured. The chosen occurrence is part of the result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Pick {
    /// The last in document order.
    Latest,
    /// The one with the longest match along `relation`; a tie goes to the later occurrence, and no match at all
    /// picks nothing.
    Longest { relation: String },
}

/// A count read at one occurrence, relative to the pending position.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Measure {
    /// Tokens from it to the pending position, itself included: the last Token is one step away.
    Steps,
    /// Boundaries of the text's structure after it.
    Boundaries,
    /// The length of its match along `relation`, and whether that match crosses a boundary (0 or 1).
    Match {
        relation: String,
    },
    MatchCrossesBoundary {
        relation: String,
    },
    /// How many nodes a path from it reaches.
    Reached {
        path: Path,
    },
}

/// What is measured, before its shape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Quantity {
    /// One: with a fitted weight, a bias.
    Unit,
    Input(EngineInput),
    /// How many occurrences are reached.
    Count(Reach),
    /// From the pending position: how many different nodes `relation` links the document's Tokens to.
    Distinct {
        relation: String,
    },
    Measure {
        reach: Reach,
        pick: Pick,
        measure: Measure,
    },
    /// The product of two features, neither a product.
    Product(Box<Feature>, Box<Feature>),
}

/// A supplied transform of one number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Shape {
    #[default]
    Identity,
    /// `ln(x)` and `ln(1 + x)`: not interchangeable in the last bit, so each is its own shape.
    Ln,
    Ln1p,
    /// `x · |x|`.
    SignedSquare,
    /// 1 when a count is in `lo..=hi` (no `hi`: no upper end), else 0.
    Within {
        lo: u64,
        hi: Option<u64>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    pub of: Quantity,
    pub shape: Shape,
}

/// A declared feature under the name evidence calls it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Named {
    pub name: String,
    pub feature: Feature,
}

/// The declarations a policy adds to its read's named types: for its gate, and for its candidates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declarations<T> {
    pub gate: Vec<T>,
    pub paths: Vec<T>,
}

/// What evaluating a feature gives. `Absent`: every relation was read and nothing was reached or picked. A
/// consumer gives a meaning to absent only; a walk that cannot be completed is an error, never a number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    Value(f64),
    Absent,
}

/// Why a declaration is refused when the model loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Undeclarable {
    /// A product has a product as a factor.
    NestedProduct,
    /// A bin is applied to a quantity that is not a count, or its ends are out of order.
    Bin,
    /// A match is read along a relation other than the prepared one.
    Match(String),
    /// A relation name is empty.
    Relation,
    /// A path follows nothing, or its test's other path does, or that path has a test of its own.
    Path,
    /// A path starts where its place in the declaration has no node: at a picked occurrence outside a measure,
    /// or anywhere else inside one.
    Origin,
}

impl Shape {
    pub(crate) fn of_count(self, n: u64) -> f64 {
        match self {
            Shape::Within { lo, hi } => f64::from(u8::from(n >= lo && hi.is_none_or(|h| n <= h))),
            other => other.of_real(n as f64),
        }
    }

    pub(crate) fn of_real(self, x: f64) -> f64 {
        match self {
            Shape::Identity => x,
            Shape::Ln => x.ln(),
            Shape::Ln1p => x.ln_1p(),
            Shape::SignedSquare => x * x.abs(),
            // refused when the model loads (`Feature::check`)
            Shape::Within { .. } => f64::NAN,
        }
    }
}

impl Reach {
    fn relation(&self) -> Option<&str> {
        match self {
            Reach::Uses { relation } | Reach::Linked { relation } => Some(relation),
            Reach::Segment | Reach::Path(_) => None,
        }
    }

    fn path(&self) -> Option<&Path> {
        match self {
            Reach::Path(path) => Some(path),
            Reach::Uses { .. } | Reach::Linked { .. } | Reach::Segment => None,
        }
    }

    /// Whether it starts from the subject's node.
    fn of_candidate(&self) -> bool {
        matches!(self, Reach::Uses { .. }) || self.path().is_some_and(Path::of_subject)
    }
}

impl Measure {
    fn path(&self) -> Option<&Path> {
        match self {
            Measure::Reached { path } => Some(path),
            _ => None,
        }
    }
}

impl Feature {
    pub fn new(of: Quantity, shape: Shape) -> Self {
        Feature { of, shape }
    }

    /// Whether the quantity is a whole number of occurrences, which a bin needs.
    fn counts(&self) -> bool {
        matches!(
            self.of,
            Quantity::Count(_) | Quantity::Distinct { .. } | Quantity::Measure { .. }
        )
    }

    fn factors(&self) -> Option<[&Feature; 2]> {
        match &self.of {
            Quantity::Product(a, b) => Some([a, b]),
            _ => None,
        }
    }

    /// Every feature of the declaration: itself, or its two factors.
    fn parts(&self) -> impl Iterator<Item = &Feature> {
        let own = self.factors().is_none().then_some(self);
        own.into_iter().chain(self.factors().into_iter().flatten())
    }

    /// The match relations it reads.
    fn matches(&self) -> impl Iterator<Item = &str> {
        self.parts()
            .flat_map(|f| {
                let Quantity::Measure { pick, measure, .. } = &f.of else {
                    return [None, None];
                };
                let picked = match pick {
                    Pick::Longest { relation } => Some(relation.as_str()),
                    Pick::Latest => None,
                };
                let measured = match measure {
                    Measure::Match { relation } | Measure::MatchCrossesBoundary { relation } => {
                        Some(relation.as_str())
                    }
                    Measure::Steps | Measure::Boundaries | Measure::Reached { .. } => None,
                };
                [picked, measured]
            })
            .flatten()
    }

    /// The relations from Tokens it reads, apart from any match.
    pub fn relations(&self) -> impl Iterator<Item = &str> {
        self.parts().filter_map(|f| match &f.of {
            Quantity::Count(reach) | Quantity::Measure { reach, .. } => reach.relation(),
            Quantity::Distinct { relation } => Some(relation),
            Quantity::Unit | Quantity::Input(_) | Quantity::Product(..) => None,
        })
    }

    /// The paths it follows, each with where the declaration puts it.
    fn sited(&self) -> impl Iterator<Item = (&Path, Site)> {
        self.parts().flat_map(|f| {
            let (reach, measure) = match &f.of {
                Quantity::Count(reach) => (Some(reach), None),
                Quantity::Measure { reach, measure, .. } => (Some(reach), Some(measure)),
                _ => (None, None),
            };
            let reached = reach.and_then(Reach::path).map(|p| (p, Site::Reach));
            let measured = measure.and_then(Measure::path).map(|p| (p, Site::Measure));
            [reached, measured].into_iter().flatten()
        })
    }

    /// The paths it follows.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.sited().map(|(path, _)| path)
    }

    /// Whether it reads the prepared match relation.
    pub fn reads_match(&self) -> bool {
        self.matches().next().is_some()
    }

    /// Whether it needs the candidates to be known already ([`EngineInput::NativeOdds`]).
    pub fn reads_odds(&self) -> bool {
        (self.parts()).any(|f| f.of == Quantity::Input(EngineInput::NativeOdds))
    }

    /// Whether it says anything about a candidate, and so cannot be a gate's.
    pub fn reads_candidate(&self) -> bool {
        self.parts().any(|f| match &f.of {
            Quantity::Input(i) => *i != EngineInput::NativeOdds,
            Quantity::Count(reach) => reach.of_candidate(),
            Quantity::Measure { reach, measure, .. } => {
                reach.of_candidate() || measure.path().is_some_and(Path::of_subject)
            }
            Quantity::Unit | Quantity::Distinct { .. } | Quantity::Product(..) => false,
        })
    }

    pub fn check(&self) -> Result<(), Undeclarable> {
        if let Some(factors) = self.factors() {
            if factors.iter().any(|f| f.factors().is_some()) {
                return Err(Undeclarable::NestedProduct);
            }
            if matches!(self.shape, Shape::Within { .. }) {
                return Err(Undeclarable::Bin);
            }
            return factors.iter().try_for_each(|f| f.check());
        }
        if let Shape::Within { lo, hi } = self.shape {
            if !self.counts() || hi.is_some_and(|h| h < lo) {
                return Err(Undeclarable::Bin);
            }
        }
        if self.relations().any(str::is_empty) {
            return Err(Undeclarable::Relation);
        }
        self.sited().try_for_each(|(path, site)| path.check(site))?;
        match self.matches().find(|r| *r != qlm_wgraph::occurrence::MATCH) {
            Some(other) => Err(Undeclarable::Match(other.into())),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
