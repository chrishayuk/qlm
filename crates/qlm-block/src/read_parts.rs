//! **Read parts**: what each of a position's reads contributes to its state, recorded while the
//! state is computed (engine requirement 16).
//!
//! ```text
//!   combined = base + Σ_parts contribution          (the read columns d .. 2d; additive)
//!   x        = combined                             (what the readout decodes)
//! ```
//!
//! The parts are recorded by the one per-position code path (`Session::position`), from
//! the values it already reads: nothing is recomputed by ablation, and the state is the same bit
//! for bit with or without a record. `base + Σ contribution` equals `combined` up to the rounding
//! of the summation order.
//!
//! `base` is the state with empty read columns. On a model with the memory stage the memory
//! columns in it are the stage's output for the full read (the stage is not additive in the
//! read), so there `base` is not the state of a model without reads.

use crate::model::Model;
use crate::route::Route;

/// Which read a part comes from, in the order a position makes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadSource {
    /// The primary head's value read.
    Primary,
}

impl ReadSource {
    /// The read whose addressing supplies this one's route.
    pub fn addressed_by(self) -> ReadSource {
        self
    }
}

impl std::fmt::Display for ReadSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadSource::Primary => write!(f, "primary"),
        }
    }
}

/// One read of one position.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadPart {
    pub source: ReadSource,
    /// The route read through. Nodes are positions of the sentence ([`crate::START_NODE`] for
    /// START).
    pub route: Route,
    /// The weighted sum before projection: the values themselves (d). Zeros where nothing was read.
    pub retrieved: Vec<f64>,
    /// What the read adds to the state's read columns (d).
    pub contribution: Vec<f64>,
}

/// The reads of one position and the states around them. Every position of a model records the
/// same sources in the same order ([`Model::read_sources`]), reads of nothing included.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadParts {
    /// The state with empty read columns (D).
    pub base: Vec<f64>,
    pub parts: Vec<ReadPart>,
    /// The state with every read added (D).
    pub combined: Vec<f64>,
}

impl ReadParts {
    pub(crate) fn add(
        &mut self,
        source: ReadSource,
        route: &Route,
        retrieved: Vec<f64>,
        contribution: Vec<f64>,
    ) {
        self.parts.push(ReadPart {
            source,
            route: route.clone(),
            retrieved,
            contribution,
        });
    }
}

impl Model {
    /// The reads every position of this model makes in a story, in order.
    pub fn read_sources(&self) -> Vec<ReadSource> {
        if !self.arm.attention {
            return Vec::new();
        }
        vec![ReadSource::Primary]
    }
}
