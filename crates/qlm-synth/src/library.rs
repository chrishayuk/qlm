//! Previously acquired programs offered to the search as reusable structure.
//!
//! A library entry is DATA: a program graph and the frame it was acquired in (its data registers
//! and constant values), supplied by the caller (for example a program this engine acquired
//! earlier). Entries are anonymous: the search sees only their structure, never a name or what
//! they compute.
//!
//! For a host task, an entry becomes one [`Block`] per way of binding it: each injective map of
//! its data registers into the host's data registers, its constants mapped to host constants of
//! the SAME VALUE (an entry whose constants the host lacks is not offered). When the search needs a
//! new node, a block is a candidate beside every instruction: its nodes are copied into the
//! program (see `qlm_program::compose`), entered at its first node, with its internal transitions
//! and controls as acquired, and every place where it would have halted left open, so the search
//! decides where the host continues. Copied nodes are not counted against the node budget: the
//! budget measures what is being acquired now.

use crate::task::Frame;
use qlm_program::compose::relabel;
use qlm_program::graph::{GraphNode, ProgramGraph};
use qlm_store::Reg;

/// A previously acquired program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub graph: ProgramGraph,
    pub frame: Frame,
}

/// An entry under one binding into the host's registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Index of the entry.
    pub entry: usize,
    /// Host register of each of the entry's data registers.
    pub binding: Vec<usize>,
    /// The entry with its registers renamed (node indices and `HALT` cells as acquired).
    pub graph: ProgramGraph,
}

impl Block {
    /// The block's nodes for placement at node `base` of the host, its exits left open.
    pub fn place(&self, base: usize) -> Vec<GraphNode> {
        relabel(&self.graph, &|r| r, base, None)
    }
}

/// All injective maps from `k` items into `0..n`, in lexicographic order.
fn injections(k: usize, n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn go(k: usize, n: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for r in 0..n {
            if !cur.contains(&r) {
                cur.push(r);
                go(k, n, cur, out);
                cur.pop();
            }
        }
    }
    go(k, n, &mut cur, &mut out);
    out
}

/// Every binding of every entry into the host frame.
pub fn blocks(entries: &[Entry], host: &Frame) -> Vec<Block> {
    let mut out = Vec::new();
    for (e, entry) in entries.iter().enumerate() {
        let constants: Option<Vec<usize>> = entry
            .frame
            .constants
            .iter()
            .map(|v| {
                host.constants
                    .iter()
                    .position(|h| h == v)
                    .map(|i| host.data + i)
            })
            .collect();
        let Some(constants) = constants else { continue };
        for binding in injections(entry.frame.data, host.data) {
            let map = |r: Reg| {
                Reg(if r.0 < entry.frame.data {
                    binding[r.0]
                } else {
                    constants[r.0 - entry.frame.data]
                })
            };
            let nodes = relabel(&entry.graph, &map, 0, Some(qlm_program::graph::Next::Halt));
            out.push(Block {
                entry: e,
                binding: binding.clone(),
                graph: ProgramGraph::new(nodes),
            });
        }
    }
    out
}
