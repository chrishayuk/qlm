//! The Goal's ordered candidates identify uses, while a Result identifies
//! shared work. Only a repeated node needs an explicit operand occurrence.
//! Keep those positions on the same Goal, bounded by the read's operand
//! count. This is working state and never part of model serialization.
use super::{BigInt, Derivations, Graph, GraphWrite, NodeId, Place, Value};
use crate::quantity::Operand;
use std::collections::HashMap;

pub(crate) const PARENTS: &str = "candidate.parents.v1";

// Goal attribute layout: positive exact integer with leading byte 1,
// then (child candidate, operand slot, parent candidate) in operand order.
// All positions are zero-based big-endian u64. No node IDs to remap.
// An empty list has no attribute. Every entry is checked against the
// actual derived_from edge. A lost occurrence must never pick a default.
const HEADER: u8 = 1;
const WIDTH: usize = 3 * 8;

fn unique(nodes: &[NodeId]) -> HashMap<NodeId, Option<usize>> {
    let mut index = HashMap::with_capacity(nodes.len());
    for (i, &n) in nodes.iter().enumerate() {
        index
            .entry(n)
            .and_modify(|entry| *entry = None)
            .or_insert(Some(i));
    }
    index
}

pub(super) fn record(d: &Derivations, nodes: &[NodeId], goal: NodeId, w: &mut Vec<GraphWrite>) {
    let index = unique(nodes);
    if index.len() == nodes.len() {
        return;
    }
    let mut uses = Vec::new();
    for (child, item) in d.items.iter().enumerate().filter(|(_, x)| x.op.is_some()) {
        for (slot, operand) in item.operands.iter().enumerate() {
            let &(Operand::Record(parent) | Operand::Derived(parent)) = operand;
            if index[&nodes[parent]].is_some() {
                continue;
            }
            if uses.is_empty() {
                uses.push(HEADER)
            }
            for i in [child, slot, parent] {
                uses.extend_from_slice(&(i as u64).to_be_bytes());
            }
        }
    }
    if !uses.is_empty() {
        w.push(GraphWrite::Attr {
            at: Place::Node(goal),
            name: PARENTS.into(),
            value: Value::Int(BigInt::from_signed_bytes_be(&uses)),
        });
    }
}

pub(crate) struct Read<'a> {
    nodes: &'a [NodeId],
    index: HashMap<NodeId, Option<usize>>,
    uses: Vec<u8>,
    next: usize,
}
impl<'a> Read<'a> {
    pub fn new(g: &Graph, goal: NodeId, nodes: &'a [NodeId]) -> Result<Self, String> {
        let uses = match g.types.get(PARENTS).and_then(|t| g.attr(goal, t)) {
            None => vec![],
            Some(Value::Int(x)) => {
                // Derivations use binary operations only. Bound the copy
                // before decoding even if the graph was edited directly.
                let max = nodes.len().saturating_mul(2 * WIDTH).saturating_add(1);
                if x.bits() > max.saturating_mul(8) as u64 {
                    return Err("too many operand occurrences".into());
                }
                let data = x.to_signed_bytes_be();
                if data.first() != Some(&HEADER)
                    || data.len() <= 1
                    || !(data.len() - 1).is_multiple_of(WIDTH)
                {
                    return Err("invalid operand occurrences".into());
                }
                data
            }
            Some(_) => return Err("invalid operand occurrence type".into()),
        };
        Ok(Self {
            nodes,
            index: unique(nodes),
            next: usize::from(!uses.is_empty()),
            uses,
        })
    }
    pub fn parent(&mut self, child: usize, slot: usize, node: NodeId) -> Result<usize, String> {
        let ix = match self
            .index
            .get(&node)
            .ok_or("a derivation consumed a node outside its read")?
        {
            Some(i) => *i,
            None => {
                let mut take = || -> Result<usize, &'static str> {
                    let (src, _) = self.uses[self.next..]
                        .split_first_chunk::<8>()
                        .ok_or("missing operand occurrence")?;
                    self.next += 8;
                    usize::try_from(u64::from_be_bytes(*src)).map_err(|_| "invalid operand ordinal")
                };
                if take()? != child || take()? != slot {
                    return Err("misplaced operand occurrence".into());
                }
                take()?
            }
        };
        if ix >= child || self.nodes.get(ix) != Some(&node) {
            return Err("invalid operand occurrence".into());
        }
        Ok(ix)
    }
    pub fn finish(self) -> Result<(), String> {
        if self.next != self.uses.len() {
            return Err("extra operand occurrence".into());
        }
        Ok(())
    }
}
