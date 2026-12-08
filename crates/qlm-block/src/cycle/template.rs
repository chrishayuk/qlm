//! Content identity of steps and templates.
//!
//! A **step's content id** is SHA-256 over a version tag, the kind, the op's content id and its operands, where an
//! operand that reads an earlier step (a Result, or a state version that step wrote) is replaced by that step's own
//! content id and the output's index. So a step's id names *what* it computes from the inputs and constants, not
//! when it was applied.
//!
//! A **template id** is SHA-256 over a version tag and the sorted list of its steps' content ids. Two derivations
//! that apply the same steps in different orders (independent steps swapped) have one template id; different
//! templates never collapse, whatever values they compute. Templates are relative to the cycle's input and
//! constant lists (`Ref::Input(k)`, `Ref::Constant(c)`), so a template replays on fresh inputs.

use super::types::{Kind, Partial, Ref, Version};
use qlm_program::capability::Id;
use sha2::{Digest, Sha256};

/// The version of what a step's and a template's content mean. Part of every id.
pub const TEMPLATE_SEMANTICS: &str = "qlm-cycle/template/1";

pub(crate) struct Hasher(Sha256);

impl Hasher {
    pub(crate) fn new(tag: &str) -> Hasher {
        let mut h = Hasher(Sha256::new());
        h.text(tag);
        h
    }
    pub(crate) fn n(&mut self, n: u64) {
        self.0.update(n.to_le_bytes());
    }
    pub(crate) fn text(&mut self, s: &str) {
        self.n(s.len() as u64);
        self.0.update(s.as_bytes());
    }
    pub(crate) fn id(&mut self, id: Id) {
        self.0.update(id.bytes());
    }
    pub(crate) fn f64(&mut self, x: f64) {
        self.0.update(x.to_bits().to_le_bytes());
    }
    pub(crate) fn finish(self) -> Id {
        let hex: String = (self.0.finalize().iter())
            .map(|b| format!("{b:02x}"))
            .collect();
        hex.parse().expect("64 lowercase hex digits are an id")
    }
}

/// The content id of a step of `kind` applying `op` to `operands` in derivation `at` (an operand reading a step
/// `at` does not have is refused).
pub fn step_content(at: &Partial, kind: Kind, op: Id, operands: &[Ref]) -> Result<Id, String> {
    let mut h = Hasher::new(TEMPLATE_SEMANTICS);
    h.text("step");
    h.n(kind.index() as u64);
    h.id(op);
    h.n(operands.len() as u64);
    let step = |j: usize| {
        (at.steps.get(j)).map(|s| s.content).ok_or(format!(
            "a reference to step {j} of a derivation of {}",
            at.depth()
        ))
    };
    for r in operands {
        match *r {
            Ref::Input(k) => {
                h.n(0);
                h.n(k as u64);
            }
            Ref::Constant(c) => {
                h.n(1);
                h.n(c as u64);
            }
            Ref::Step { step: j, output } => {
                h.n(2);
                h.id(step(j)?);
                h.n(output as u64);
            }
            Ref::State {
                entity,
                version: Version::Initial,
            } => {
                h.n(3);
                h.n(entity as u64);
            }
            Ref::State {
                entity,
                version: Version::Step { step: j, output },
            } => {
                h.n(4);
                h.n(entity as u64);
                h.id(step(j)?);
                h.n(output as u64);
            }
        }
    }
    Ok(h.finish())
}

/// The id of the template made of steps with these content ids (in any order).
pub fn template_id(contents: &[Id]) -> Id {
    let mut sorted = contents.to_vec();
    sorted.sort();
    let mut h = Hasher::new(TEMPLATE_SEMANTICS);
    h.text("template");
    h.n(sorted.len() as u64);
    for c in sorted {
        h.id(c);
    }
    h.finish()
}
