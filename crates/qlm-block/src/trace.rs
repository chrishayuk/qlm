//! **Trace and replay.** Provenance for every prediction, and the interventions that replay
//! can apply to it.
//!
//! A position's stages run in dependency order ([`Stage`]); an intervention invalidates a stage
//! and everything after it at the positions it touches, and replay recomputes only those:
//!
//! | intervention | recomputed |
//! |---|---|
//! | a read slot's node or weight, or a whole route (position t) | read, transform, decode at t |
//! | a memory value | transform, decode where that key was active |
//! | a memory key | transform, decode everywhere (nearest keys may change) |
//! | a decoder column | decode everywhere |
//!
//! Not yet: input embeddings (they reach addressing, routes and reads at every later
//! position that sees the token).

use crate::memory::Activation;
use crate::route::{self, Route};

/// How much an execution records. Every mode computes identical predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Predictions only: no per-position records.
    Fast,
    /// Routes, reads, memory activations and states, without the logits (not replayable).
    Inspect,
    /// Everything, including per-position logits, so the trace can be replayed.
    Replay,
}

/// The result of [`crate::Model::execute`].
#[derive(Clone, Debug)]
pub struct Execution {
    pub logp: Vec<f64>,
    pub trace: Option<Trace>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Address = 0,
    Route = 1,
    Read = 2,
    Transform = 3,
    Decode = 4,
}

#[derive(Clone, Debug)]
pub enum Intervention {
    ReplaceSlot {
        pos: usize,
        slot: usize,
        node: usize,
    },
    SetSlotWeight {
        pos: usize,
        slot: usize,
        weight: f64,
    },
    SetRoute {
        pos: usize,
        route: Route,
    },
    MemoryValue {
        key: usize,
        value: Vec<f64>,
    },
    MemoryKey {
        key: usize,
        value: Vec<f64>,
    },
    DecoderColumn {
        class: usize,
        column: Vec<f64>,
    },
}

/// A recorded run: every stage's output at every position.
#[derive(Clone, Debug)]
pub struct Trace {
    pub seq: Vec<usize>,
    pub cur: Vec<usize>,
    pub routes: Vec<Route>,
    pub r: Vec<Vec<f64>>,
    pub act: Vec<Option<Activation>>,
    pub f: Vec<Vec<f64>>,
    pub x: Vec<f64>, // L x D states
    pub z: Vec<f64>, // L x V1 logits
    pub lse: Vec<f64>,
    pub logp: Vec<f64>,
}

impl Trace {
    /// Whether the trace kept its logits (Replay mode), as replay and slot alternatives need.
    pub fn replayable(&self) -> bool {
        !self.z.is_empty() || self.seq.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct Replay {
    pub logp: Vec<f64>,
    /// Recomputations by stage (index = `Stage as usize`).
    pub recomputed: [usize; 5],
    pub positions: Vec<usize>,
}

impl Replay {
    /// Change in summed log-probability (nats): positive when the intervention helps.
    pub fn gain(&self, tr: &Trace) -> f64 {
        self.logp.iter().sum::<f64>() - tr.logp.iter().sum::<f64>()
    }
}

/// Summed evaluation statistics (sufficient statistics; merge by addition).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Eval {
    pub nats: f64,
    pub n: usize,
    pub covered: usize,
    pub reads: usize,
    pub mass: f64,
}

impl Eval {
    pub fn of(tr: &Trace) -> Self {
        let (covered, reads, mass) = route::stats(&tr.routes);
        Eval {
            nats: -tr.logp.iter().sum::<f64>(),
            n: tr.seq.len(),
            covered,
            reads,
            mass,
        }
    }
    pub fn add(&mut self, o: &Eval) {
        self.nats += o.nats;
        self.n += o.n;
        self.covered += o.covered;
        self.reads += o.reads;
        self.mass += o.mass;
    }
    pub fn bits(&self) -> f64 {
        self.nats / self.n.max(1) as f64 / std::f64::consts::LN_2
    }
}
