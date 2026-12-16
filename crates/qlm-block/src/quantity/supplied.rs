//! Supplied ALU operations as programs: each binary ALU operation a derivation offers is a one-node program
//! graph, executed by the one program executor (`qlm_program::exec`, through [`Invocable`]) exactly as an
//! acquired capability is. There is then one execution path for supplied and acquired operations (RETIREMENT-PLAN
//! T1.1; review C1/H1). A supplied operation stays labelled Supplied on the graph: it is the same
//! [`Transform::Alu`] as before, so derivations, their order and their provenance are unchanged.

use crate::invoke::Invocable;
use crate::quantity::Domain;
use qlm_alu::{Alu, AluOp, Value};
use qlm_program::contract::{Limit, Outcome};

/// What one application of a supplied operation gave: its value, or nothing, and whether a caller bound (the ALU's
/// result or work bits) refused it, as [`qlm_alu::ErrorClass::Resource`] does for a direct ALU call.
pub fn apply(op: &Invocable, a: &Value, b: &Value, alu: &Alu) -> (Option<Value>, bool) {
    // No allowance beyond the program's own: the execution is bounded by `min(work, allowance)` = the supplied
    // program's `work` (6 steps, see [`supplied`]) and by its declared step bound (max 6), and the ALU's bit limits
    // are the caller's `alu`. u64::MAX here hides no limit; it only adds none.
    match op
        .apply_outcome(&[a.clone(), b.clone()], alu, u64::MAX)
        .outcome
    {
        Outcome::Success(mut v) if v.len() == 1 => (v.pop(), false),
        Outcome::Exhausted(Limit::ResultBits | Limit::WorkBits) => (None, true),
        _ => (None, false),
    }
}

/// The binary ALU operation `op` as a program: one APPLY node, out = op(in1, in2), then halt. Its id is the
/// program's content id; its domain is every value (the ALU's own refusals are the program's); its step allowance
/// covers the one node with room to spare (the node is one step whatever its arguments).
pub fn supplied(op: AluOp) -> Result<Invocable, String> {
    let v = serde_json::json!({"frame": {"data": 4, "constants": [0, 1]},
        "nodes": [[op.name(), 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
        "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                      "steps": {"base": 6, "per_unit": 0, "max": 6}}});
    let program = qlm_program::capability::json::operation_from_json(&v)
        .map_err(|e| format!("supplied {}: {e}", op.name()))?;
    let id = qlm_program::capability::id(&program)
        .map_err(|e| format!("supplied {}: {e:?}", op.name()))?;
    let c = Invocable {
        id,
        name: format!("supplied.{}", op.name()),
        op: program,
        domain: Domain::Any,
        work: 6,
        store_bits: u64::MAX,
        contract: None,
    };
    c.check()?;
    Ok(c)
}
