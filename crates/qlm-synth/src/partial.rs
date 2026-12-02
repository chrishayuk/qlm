//! A node under construction whose CONTROL is not yet decided.
//!
//! A node's instruction is chosen when the node is created, but its control (always the same
//! successor, or one of the register comparisons) is not: the node keeps every control that is
//! still consistent with what the examples have done there, each with its own cells. When an
//! example arrives (its instruction executed), every surviving control puts the state in one of
//! its cells:
//! - if all of them agree on a defined successor, the example simply follows it;
//! - otherwise the search chooses a successor, and the controls that contradict it are dropped.
//!
//! This is exact, not a heuristic: a complete program with control `c` corresponds to the branch
//! in which `c` survives, so nothing is lost, while the controls that no observation has told
//! apart are explored once instead of once each. When a program is complete, the first surviving
//! control (in the space's order, so `Always` when it survives) is its control.

use crate::run::cell;
use qlm_program::graph::{Control, GraphNode, Next};
use qlm_step::Instr;

/// A node under construction.
#[derive(Clone, Debug)]
pub struct PartialNode {
    pub instr: Instr,
    /// The controls still consistent with every visit, with the cells those visits fixed.
    pub controls: Vec<Control>,
}

/// What the controls say about one arrival.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Every surviving control leads to this successor.
    Follow(Next),
    /// The successor is not determined: the search must choose it.
    Open,
}

fn cell_mut(control: &mut Control, c: usize) -> &mut Option<Next> {
    match control {
        Control::Always(t) => t,
        Control::Compare { cells, .. } => &mut cells[c],
    }
}

fn get(control: &Control, c: usize) -> Option<Next> {
    match control {
        Control::Always(t) => *t,
        Control::Compare { cells, .. } => cells[c],
    }
}

impl PartialNode {
    pub fn new(instr: Instr, controls: &[Control]) -> PartialNode {
        PartialNode {
            instr,
            controls: controls.to_vec(),
        }
    }

    /// The decision for an arrival in state `regs` (after the instruction).
    pub fn decide(&self, regs: &[i64]) -> Decision {
        let mut agreed = None;
        for control in &self.controls {
            match get(control, cell(control, regs)) {
                None => return Decision::Open,
                Some(t) if agreed.is_some_and(|a| a != t) => return Decision::Open,
                Some(t) => agreed = Some(t),
            }
        }
        agreed.map_or(Decision::Open, Decision::Follow)
    }

    /// Records that an arrival in state `regs` goes to `t`; false if no control can do that.
    pub fn commit(&mut self, regs: &[i64], t: Next) -> bool {
        self.controls.retain_mut(|control| {
            let c = cell(control, regs);
            let slot = cell_mut(control, c);
            match slot {
                Some(x) => *x == t,
                None => {
                    *slot = Some(t);
                    true
                }
            }
        });
        !self.controls.is_empty()
    }

    /// The distinct successors the surviving controls already use, in order of appearance.
    pub fn used(&self) -> Vec<Next> {
        let mut used = Vec::new();
        for control in &self.controls {
            let cells: &[Option<Next>] = match control {
                Control::Always(t) => std::slice::from_ref(t),
                Control::Compare { cells, .. } => cells,
            };
            for t in cells.iter().flatten() {
                if !used.contains(t) {
                    used.push(*t);
                }
            }
        }
        used
    }

    /// The node, with the first surviving control.
    pub fn resolve(&self) -> GraphNode {
        GraphNode {
            instr: self.instr.clone(),
            control: self.controls[0].clone(),
        }
    }
}
