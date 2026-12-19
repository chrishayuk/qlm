//! Caller-declared constant operands (engine requirement R11b).
//!
//! A constant is a **Quantity node** the caller writes (not read from the text): an exact `value`, the attribute
//! [`CONSTANT`] = `true`, and provenance Supplied with op `"constant"` (declared as given, never learned). The engine
//! declares no constant itself: which constants exist (1, 0, 10, ...) is the caller's knowledge, written as data.
//! [`super::operands`] offers constants as operands (features `kind:constant`, `constant:<value>`), so a capability
//! such as `add` can bind one (`successor = add(x, 1)`), and the Result's `derived_from` names the constant node.

use crate::cycle::{apply_writes, GraphWrite, Place, WriteRefusal};
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Graph, Mode, NodeKind, Provenance, StateError};

/// The attribute that marks a Quantity node as a caller-declared constant (value `true`).
pub const CONSTANT: &str = "constant";

/// Writes a constant operand node holding `value` (an integer, ratio or truth value) and returns it, as one write
/// list ([`apply_writes`]), so a refusal writes nothing and is the list's typed refusal.
pub fn write_constant(
    g: &mut Graph,
    t: &QuantityTypes,
    value: Value,
) -> Result<NodeId, WriteRefusal> {
    if !matches!(value, Value::Int(_) | Value::Rat(_) | Value::Bool(_)) {
        return Err(WriteRefusal::State(StateError::Malformed(
            "a constant is an integer, a ratio or a truth value",
        )));
    }
    // the node, its value and its mark: one checked list
    let w = [
        GraphWrite::Node {
            kind: NodeKind::Quantity,
            provenance: Provenance {
                mode: Mode::Supplied,
                by: None,
                op: CONSTANT.to_string(),
            },
        },
        GraphWrite::Attr {
            at: Place::New(0),
            name: g.types.name(t.value).to_string(),
            value,
        },
        GraphWrite::Attr {
            at: Place::New(0),
            name: CONSTANT.to_string(),
            value: Value::Bool(true),
        },
    ];
    let applied = apply_writes(g, None, &w)?;
    Ok(applied.nodes[0].1)
}

/// Whether `n` is a Quantity node marked as a constant (reads only: a graph that never declared one has none).
pub fn is_constant(g: &Graph, n: NodeId) -> bool {
    g.kind(n) == Some(NodeKind::Quantity)
        && (g.types.get(CONSTANT)).is_some_and(|c| g.attr(n, c) == Some(&Value::Bool(true)))
}
