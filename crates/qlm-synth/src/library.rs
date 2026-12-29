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

use crate::space::{SpaceError, MAX_CANDIDATES};
use crate::task::Frame;
use qlm_program::compose::relabel;
use qlm_program::graph::{Action, GraphError, GraphNode, Next, Operation, ProgramGraph};
use qlm_program::store::Reg;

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
    /// The entry with its registers renamed (node indices and `HALT` cells as acquired); its calls
    /// refer to the space's operations.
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

/// The number of injective maps from `k` items into `0..n` (saturating).
fn injection_count(k: usize, n: usize) -> usize {
    if k > n {
        return 0;
    }
    (n - k + 1..=n).fold(1, usize::saturating_mul)
}

impl Entry {
    /// Checks the graph, what it depends on, and every register it names against its frame.
    pub fn validate(&self) -> Result<(), GraphError> {
        self.graph.validate()?;
        self.graph
            .validate_frame(self.frame.data, self.frame.constants.len())
    }
}

/// Every binding of every entry into the host frame, and the operations the entries' calls refer
/// to: a block's calls name them by position in a list that already holds `first` operations.
pub fn blocks(
    entries: &[Entry],
    host: &Frame,
    first: usize,
) -> Result<(Vec<Block>, Vec<Operation>), SpaceError> {
    let (mut out, mut operations) = (Vec::new(), Vec::new());
    for (e, entry) in entries.iter().enumerate() {
        entry
            .validate()
            .map_err(|error| SpaceError::BadEntry { entry: e, error })?;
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
        if injection_count(entry.frame.data, host.data) > MAX_CANDIDATES - out.len() {
            return Err(SpaceError::TooLarge);
        }
        let offset = first + operations.len();
        operations.extend(entry.graph.operations.iter().cloned());
        for binding in injections(entry.frame.data, host.data) {
            let map = |r: Reg| {
                Reg(if r.0 < entry.frame.data {
                    binding[r.0]
                } else {
                    constants[r.0 - entry.frame.data]
                })
            };
            let mut nodes = relabel(&entry.graph, &map, 0, Some(Next::Halt));
            for n in &mut nodes {
                if let Action::Call(c) = &mut n.action {
                    c.operation += offset;
                }
            }
            out.push(Block {
                entry: e,
                binding: binding.clone(),
                graph: ProgramGraph::new(nodes),
            });
        }
    }
    Ok((out, operations))
}
