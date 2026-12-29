//! The canonical JSON form of a capability library, and of the programs and operations it holds.
//!
//! **The store form** ([`capabilities`], [`capabilities_json`], [`merge`]):
//! ```text
//! {"capabilities": {ID: {"frame": FRAME, "nodes": [NODE, ...], "dependencies": [ID, ...], "interface": INTERFACE}},
//!  "ids": [ID, ...]}
//! ```
//! `ids` is written by [`merge`] (the ids of the promoted entries it added, in order); a reader of a library takes
//! `capabilities` only. Reading checks the library whole: every entry has the id it is stored under (its content
//! hash, [`super::Id`]) and finds every dependency ([`Library::from_entries`]).
//!
//! **A program** (an ENTRY) is `{"frame": {"data": n, "constants": [c, ...]}, "nodes": [NODE, ...], "operations":
//! [ENTRY with an interface, ...]}` (`operations`: what its calls refer to, in order; none if absent; `rules` is
//! allowed and ignored). **An operation** is an entry with `"interface": {"inputs": [r, ...], "output": r, "steps":
//! {"base": n, "per_unit": n, "max": n}, "memory": "none" | "read_only" | "window"}` ([`operation_from_json`]).
//! NODE is [`nodes::node_json`]'s form.
//!
//! What was added to the interface since these forms were fixed is written ONLY WHERE IT IS USED,
//! so every document written before reads and writes back unchanged:
//! - an operation with several outputs has `"outputs": [r, r, ...]` in its interface IN PLACE OF
//!   `"output": r` (two or more; one output is always written `"output"`);
//! - a call with several destinations has the list of them in place of `dst`;
//! - a call with a window has an eighth field `[base, stride, len]` (registers);
//! - `"memory": "window"` declares an operation that reads only relative to a window;
//! - a register copy (`WRITE dst src`, both registers; an effect's bare-input term compiles to one) is op
//!   `COPY` with `b` = `a` = `src`, like `LOAD`.
//!
//! This is the one implementation of these forms. `qlm-synth`'s request, result, export and import forms are
//! built on it (and re-export its functions as `qlm_synth::json::*`); a checkpoint's `capabilities/1` section
//! is the store form (`qlm_block::sections`).

pub mod fields;
mod nodes;

use super::{Capability, Id, Library};
use crate::graph::{Memory, Operation, ProgramGraph, StepBound};
use crate::store::Reg;
use fields::{field, ints, limit, only, uint};
use nodes::regs;
pub use nodes::{node_json, parse_nodes};
use qlm_alu::BigInt;
use serde_json::{json, Value};

/// The register file of the JSON form: `data` writable registers (`r0 .. r<data-1>`), followed by read-only
/// registers holding the given constant values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub data: usize,
    pub constants: Vec<i64>,
}

impl Frame {
    pub fn registers(&self) -> usize {
        self.data + self.constants.len()
    }

    /// The value of register `r` if it is a constant register.
    pub fn constant(&self, r: usize) -> Option<i64> {
        r.checked_sub(self.data)
            .and_then(|i| self.constants.get(i).copied())
    }
}

/// The largest frame accepted (a limit of the engine, far beyond what can be searched).
pub const MAX_REGISTERS: usize = 1024;

/// A frame (`{"data": n, "constants": [c, ...]}`).
pub fn frame(v: &Value) -> Result<Frame, String> {
    only(v, "frame", &["data", "constants"])?;
    Ok(Frame {
        data: uint(v, "data")? as usize,
        constants: ints(field(v, "constants")?, "constants")?,
    })
}

/// A program (an ENTRY, see the module documentation), checked against its frame.
pub fn program(v: &Value) -> Result<(ProgramGraph, Frame), String> {
    only(
        v,
        "library entry",
        &["frame", "nodes", "operations", "rules", "interface"],
    )?;
    let operations = match v.get("operations") {
        None => Vec::new(),
        Some(o) => o
            .as_array()
            .ok_or("`operations` must be an array")?
            .iter()
            .map(|o| operation(o, field(o, "interface")?))
            .collect::<Result<_, _>>()?,
    };
    let graph = ProgramGraph {
        nodes: parse_nodes(field(v, "nodes")?)?,
        operations,
    };
    let frame = frame(field(v, "frame")?)?;
    if frame.data.saturating_add(frame.constants.len()) > MAX_REGISTERS {
        return Err("library entry: frame too large".into());
    }
    graph
        .validate()
        .and_then(|()| graph.validate_frame(frame.data, frame.constants.len()))
        .map_err(|e| format!("library entry: {e:?}"))?;
    Ok((graph, frame))
}

/// A promoted library operation (an entry with its `interface`, the form a request's `operations` use).
pub fn operation_from_json(v: &Value) -> Result<Operation, String> {
    operation(
        v,
        v.get("interface")
            .ok_or("an operation needs an `interface`")?,
    )
}

struct Interface {
    inputs: Vec<Reg>,
    outputs: Vec<Reg>,
    steps: StepBound,
    memory: Memory,
}

fn interface_of(interface: &Value) -> Result<Interface, String> {
    only(
        interface,
        "interface",
        &["inputs", "output", "outputs", "steps", "memory"],
    )?;
    let outputs = match (interface.get("output"), interface.get("outputs")) {
        (Some(_), None) => vec![Reg(uint(interface, "output")? as usize)],
        (None, Some(o)) => Some(regs(o, "outputs")?)
            .filter(|o| o.len() > 1)
            .ok_or("`outputs` lists two or more registers (one is written `output`)")?,
        _ => return Err("an interface has `output` or `outputs`".into()),
    };
    let steps = field(interface, "steps")?;
    only(steps, "steps", &["base", "per_unit", "max"])?;
    Ok(Interface {
        inputs: regs(field(interface, "inputs")?, "inputs")?,
        outputs,
        steps: StepBound {
            base: uint(steps, "base")?,
            per_unit: uint(steps, "per_unit")?,
            max: limit(steps, "max")?,
        },
        memory: match interface.get("memory").map(Value::as_str) {
            None | Some(Some("none")) => Memory::None,
            Some(Some("read_only")) => Memory::ReadOnly,
            Some(Some("window")) => Memory::Window,
            Some(_) => return Err("`memory` must be \"none\", \"read_only\" or \"window\"".into()),
        },
    })
}

/// A promoted library entry `v` with its `interface`.
pub fn operation(v: &Value, interface: &Value) -> Result<Operation, String> {
    let (graph, frame) = program(v)?;
    let i = interface_of(interface)?;
    let op = Operation {
        graph,
        data: frame.data,
        constants: frame.constants.iter().map(|&c| int_value(c)).collect(),
        inputs: i.inputs,
        outputs: i.outputs,
        steps: i.steps,
        memory: i.memory,
    };
    if op.inputs.is_empty() {
        return Err("an operation takes at least one argument".into());
    }
    if !op.is_valid() {
        return Err("library operation: its interface does not fit its frame".into());
    }
    Ok(op)
}

/// `graph` in `frame`, with the operations its calls refer to, as a library entry.
pub fn program_json(graph: &ProgramGraph, frame: &Frame) -> Result<Value, String> {
    let operations: Result<Vec<Value>, String> =
        graph.operations.iter().map(operation_json).collect();
    Ok(json!({
        "frame": {"data": frame.data, "constants": frame.constants},
        "nodes": node_json(graph, frame)?,
        "operations": operations?,
    }))
}

/// An operation as a library entry with its interface (read by [`operation_from_json`]).
pub fn operation_json(op: &Operation) -> Result<Value, String> {
    let mut v = program_json(&op.graph, &int_frame(op.data, &op.constants)?)?;
    v["interface"] = interface_json(&op.inputs, &op.outputs, op.steps, op.memory);
    Ok(v)
}

/// An id from its text (64 lowercase hex digits).
pub fn id_of(v: &Value) -> Result<Id, String> {
    v.as_str()
        .ok_or("an id must be a string")?
        .parse()
        .map_err(|e| format!("{e:?}"))
}

/// The library of `v`'s `capabilities` (the store form; none if absent), checked whole.
pub fn capabilities(v: &Value) -> Result<Library, String> {
    let Some(c) = v.get("capabilities") else {
        return Ok(Library::new());
    };
    let entries = (c.as_object().ok_or("`capabilities` must be an object")?)
        .iter()
        .map(|(id, e)| {
            only(
                e,
                "capability",
                &["frame", "nodes", "dependencies", "interface"],
            )?;
            let interface = field(e, "interface")?;
            let (frame, nodes) = (frame(field(e, "frame")?)?, parse_nodes(field(e, "nodes")?)?);
            let i = interface_of(interface)?;
            let dependencies = (field(e, "dependencies")?.as_array())
                .ok_or("`dependencies` must be an array")?
                .iter()
                .map(id_of)
                .collect::<Result<_, _>>()?;
            let c = Capability {
                nodes,
                dependencies,
                data: frame.data,
                constants: frame.constants.iter().map(|&c| int_value(c)).collect(),
                inputs: i.inputs,
                outputs: i.outputs,
                steps: i.steps,
                memory: i.memory,
            };
            Ok((id_of(&json!(id))?, c))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Library::from_entries(entries).map_err(|e| format!("capabilities: {e:?}"))
}

/// A library as the value of a store's `capabilities` (read back by [`capabilities`]).
pub fn capabilities_json(l: &Library) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    for (id, c) in l.entries() {
        let frame = int_frame(c.data, &c.constants)?;
        let graph = ProgramGraph::new(c.nodes.clone());
        let e = json!({
            "frame": {"data": frame.data, "constants": frame.constants},
            "nodes": node_json(&graph, &frame)?,
            "dependencies": c.dependencies.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "interface": interface_json(&c.inputs, &c.outputs, c.steps, c.memory),
        });
        out.insert(id.to_string(), e);
    }
    Ok(Value::Object(out))
}

/// Merges documents: each may hold `capabilities` and a `library` of entries with interfaces, which are
/// added. The result has every capability once, and the ids of the library entries, in order.
pub fn merge(documents: &[Value]) -> Result<Value, String> {
    let (mut all, mut ids) = (Library::new(), Vec::new());
    for d in documents {
        only(d, "document", &["capabilities", "library", "ids"])?;
        all.merge(&capabilities(d)?).map_err(|e| format!("{e:?}"))?;
        if let Some(l) = d.get("library") {
            for e in l.as_array().ok_or("`library` must be an array")? {
                let op = operation(e, field(e, "interface")?)?;
                let id = all.insert(&op).map_err(|e| format!("{e:?}"))?;
                ids.push(id.to_string());
            }
        }
    }
    Ok(json!({"capabilities": capabilities_json(&all)?, "ids": ids}))
}

fn interface_json(inputs: &[Reg], outputs: &[Reg], steps: StepBound, memory: Memory) -> Value {
    let memory = match memory {
        Memory::None => "none",
        Memory::ReadOnly => "read_only",
        Memory::Window => "window",
    };
    let mut v = json!({
        "inputs": inputs.iter().map(|r| r.0).collect::<Vec<_>>(),
        "steps": {"base": steps.base, "per_unit": steps.per_unit, "max": steps.max},
        "memory": memory,
    });
    match outputs {
        [one] => v["output"] = json!(one.0),
        _ => v["outputs"] = json!(outputs.iter().map(|r| r.0).collect::<Vec<_>>()),
    }
    v
}

fn int_value(c: i64) -> qlm_alu::Value {
    qlm_alu::Value::Int(BigInt::from(c))
}

fn int_frame(data: usize, constants: &[qlm_alu::Value]) -> Result<Frame, String> {
    let constants = constants
        .iter()
        .map(|v| match v {
            qlm_alu::Value::Int(i) => {
                i64::try_from(i).map_err(|_| format!("a constant beyond 64 bits: {i}"))
            }
            other => Err(format!("a constant that is not an integer: {other}")),
        })
        .collect::<Result<_, _>>()?;
    Ok(Frame { data, constants })
}
