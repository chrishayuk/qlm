//! A Result node written on its own, for tests that need one as an input.
use qlm_alu::Value;
use qlm_block::cycle::{apply_writes, WriteRefusal};
use qlm_block::quantity::graph::result_writes;
use qlm_block::state::{Graph, NodeId, Provenance, TypeId};

/// Writes a computed value as a Result node on its own.
pub fn write_result(
    g: &mut Graph,
    types: (TypeId, TypeId),
    value: Value,
    from: &[NodeId],
    prov: Provenance,
) -> Result<NodeId, WriteRefusal> {
    let writes = result_writes(g, types, value, from, prov);
    Ok(apply_writes(g, None, &writes)?.nodes[0].1)
}
