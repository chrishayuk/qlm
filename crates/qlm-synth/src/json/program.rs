//! Programs, operations and capabilities as JSON (see [`crate::json`] for the forms).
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

use super::{field, ints, limit, only, uint};
use crate::library::Entry;
use crate::task::{Frame, MAX_REGISTERS};
use qlm_alu::{AluOp, BigInt};
use qlm_program::capability::{Capability, Id, Library};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound, WindowRegs,
};
use qlm_step::{Instr, Operand, Target};
use qlm_store::Reg;
use serde_json::{json, Value};

pub(super) fn frame(v: &Value) -> Result<Frame, String> {
    only(v, "frame", &["data", "constants"])?;
    Ok(Frame {
        data: uint(v, "data")? as usize,
        constants: ints(field(v, "constants")?, "constants")?,
    })
}

/// A library entry (see the module documentation), nodes as [`node_json`] writes them.
pub(super) fn entry(v: &Value) -> Result<Entry, String> {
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
    let e = Entry {
        graph: ProgramGraph {
            nodes: parse_nodes(field(v, "nodes")?)?,
            operations,
        },
        frame: frame(field(v, "frame")?)?,
    };
    if e.frame.data.saturating_add(e.frame.constants.len()) > MAX_REGISTERS {
        return Err("library entry: frame too large".into());
    }
    e.validate().map_err(|e| format!("library entry: {e:?}"))?;
    Ok(e)
}

fn regs(v: &Value, what: &str) -> Result<Vec<Reg>, String> {
    ints(v, what)?
        .into_iter()
        .map(|r| {
            usize::try_from(r)
                .map(Reg)
                .map_err(|_| format!("`{what}`: bad register"))
        })
        .collect()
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

/// A promoted library entry (see the module documentation).
pub(super) fn operation(v: &Value, interface: &Value) -> Result<Operation, String> {
    let Entry { graph, frame } = entry(v)?;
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

/// Parses nodes written by [`node_json`] (the inverse, for register operands). A register compared
/// with itself with three equal cells is the form's encoding of `Always`.
pub fn parse_nodes(v: &Value) -> Result<Vec<GraphNode>, String> {
    let items = v.as_array().ok_or("`nodes` must be an array")?;
    let k = items.len() as u64;
    let r = |x: &Value| {
        x.as_u64()
            .map(|n| Reg(n as usize))
            .ok_or("a register must be an index")
    };
    items
        .iter()
        .map(|n| {
            let f = n
                .as_array()
                .filter(|f| f.len() == 7 || f.len() == 8)
                .ok_or("a node is [op, dst, a, b, p, q, cells] (a call may add a window)")?;
            let (p, q) = (r(&f[4])?, r(&f[5])?);
            let dsts = match &f[1] {
                Value::Array(list) if list.len() > 1 => {
                    list.iter().map(r).collect::<Result<Vec<_>, _>>()?
                }
                Value::Array(_) => return Err("a list of destinations has two or more".into()),
                one => vec![r(one)?],
            };
            let dst = dsts[0];
            let window = match f.get(7).map(|w| regs(w, "window")) {
                None => None,
                Some(w) => match w?[..] {
                    [base, stride, len] => Some(WindowRegs { base, stride, len }),
                    _ => return Err("a window is [base, stride, len]".into()),
                },
            };
            let name = f[0].as_str().ok_or("op must be a string")?;
            let call = name
                .strip_prefix('L')
                .filter(|j| !j.is_empty() && j.bytes().all(|c| c.is_ascii_digit()));
            if call.is_none() && (window.is_some() || dsts.len() > 1) {
                return Err("only a call has several destinations or a window".into());
            }
            let action = match name {
                "LOAD" if f[2] == f[3] => Action::Instr(Instr::Read {
                    dst,
                    addr: Operand::Reg(r(&f[2])?),
                }),
                "LOAD" => return Err("LOAD has one address: a and b must be equal".to_string()),
                "COPY" if f[2] == f[3] => Action::Instr(Instr::Write {
                    target: Target::Reg(dst),
                    src: Operand::Reg(r(&f[2])?),
                }),
                "COPY" => return Err("COPY has one source: a and b must be equal".to_string()),
                _ if call.is_some() => Action::Call(Call {
                    operation: call.and_then(|j| j.parse().ok()).ok_or("bad call")?,
                    window,
                    dsts,
                    args: match &f[2] {
                        Value::Array(list) if f[3].is_null() => {
                            list.iter().map(r).collect::<Result<_, _>>()?
                        }
                        _ => vec![r(&f[2])?, r(&f[3])?],
                    },
                }),
                name => Action::Instr(Instr::Apply {
                    op: Some(name.parse::<AluOp>())
                        .and_then(Result::ok)
                        .ok_or_else(|| format!("unknown operation {name}"))
                        .and_then(|op| match op.arity() {
                            2 => Ok(op),
                            _ => Err(format!("{name} is not a binary operation")),
                        })?,
                    dst,
                    args: vec![Operand::Reg(r(&f[2])?), Operand::Reg(r(&f[3])?)],
                }),
            };
            let cells = f[6]
                .as_array()
                .filter(|c| c.len() == 3)
                .ok_or("cells are [lt, eq, gt]")?;
            let cell = |c: &Value| -> Result<Option<Next>, String> {
                match c {
                    Value::Null => Ok(None),
                    c => match c.as_u64().ok_or("a cell is a node index or null")? {
                        t if t == k => Ok(Some(Next::Halt)),
                        t if t < k => Ok(Some(Next::Node(t as usize))),
                        t => Err(format!("cell target {t} out of range")),
                    },
                }
            };
            let cells = [cell(&cells[0])?, cell(&cells[1])?, cell(&cells[2])?];
            let control = if p == q && cells[0] == cells[1] && cells[1] == cells[2] {
                Control::Always(cells[0])
            } else {
                Control::Compare { a: p, b: q, cells }
            };
            Ok(GraphNode { action, control })
        })
        .collect()
}

fn reg(o: &Operand) -> Result<Value, String> {
    match o {
        Operand::Reg(r) => Ok(json!(r.0)),
        Operand::Lit(v) => Err(format!("a literal operand has no JSON form: {v}")),
    }
}

/// A node as `[op, dst, a, b, p, q, [lt, eq, gt]]`: targets are node indices, the number of
/// nodes for HALT, or null for an empty cell. `Always(t)` is written as a comparison of the first
/// constant register with itself whose three cells are `t` (the same behaviour; register 0 in a
/// frame with no constants). So a comparison of a DATA register with itself whose three cells agree
/// has no JSON form (it would read back as `Always`, which cannot fail where the comparison does, on
/// a value that is not a number): it is refused. `READ` is written
/// as op `LOAD` with `b` = `a`, and a register copy (`WRITE` of a register to a register) as op `COPY`
/// with `b` = `a`.
pub fn node_json(graph: &ProgramGraph, frame: &Frame) -> Result<Value, String> {
    let k = graph.nodes.len();
    let target = |t: Option<Next>| match t {
        None => Value::Null,
        Some(Next::Halt) => json!(k),
        Some(Next::Node(j)) => json!(j),
    };
    // any register serves: an `Always` node compares it with itself
    let c0 = if frame.constants.is_empty() {
        0
    } else {
        frame.data
    };
    let nodes: Result<Vec<Value>, String> = (graph.nodes.iter())
        .map(|n| {
            let mut window = None;
            let (op, dst, a, b) = match &n.action {
                Action::Instr(Instr::Apply { op, dst, args }) if args.len() == 2 => (
                    op.name().to_string(),
                    json!(dst.0),
                    reg(&args[0])?,
                    reg(&args[1])?,
                ),
                Action::Instr(Instr::Read { dst, addr }) => {
                    ("LOAD".to_string(), json!(dst.0), reg(addr)?, reg(addr)?)
                }
                Action::Instr(Instr::Write {
                    target: Target::Reg(dst),
                    src: src @ Operand::Reg(_),
                }) => ("COPY".to_string(), json!(dst.0), reg(src)?, reg(src)?),
                Action::Call(c) => {
                    let args: Vec<usize> = c.args.iter().map(|r| r.0).collect();
                    let (a, b) = match args[..] {
                        [x, y] => (json!(x), json!(y)),
                        _ => (json!(args), Value::Null),
                    };
                    window = c.window.map(|w| json!([w.base.0, w.stride.0, w.len.0]));
                    let dst = match c.dsts[..] {
                        [one] => json!(one.0),
                        _ => json!(c.dsts.iter().map(|r| r.0).collect::<Vec<_>>()),
                    };
                    (format!("L{}", c.operation), dst, a, b)
                }
                Action::Instr(other) => {
                    return Err(format!("an instruction with no JSON form: {other}"))
                }
            };
            let (p, q, cells) = match &n.control {
                Control::Always(t) => (c0, c0, [*t; 3]),
                Control::Compare { a, b, cells }
                    if a == b
                        && a.0 < frame.data
                        && cells[0] == cells[1]
                        && cells[1] == cells[2] =>
                {
                    return Err(format!(
                        "a comparison of data register {} with itself whose cells agree has no \
                         JSON form (it reads as `Always`)",
                        a.0
                    ))
                }
                Control::Compare { a, b, cells } => (a.0, b.0, *cells),
            };
            let cells = cells.iter().map(|t| target(*t)).collect::<Vec<_>>();
            let mut node = vec![json!(op), dst, a, b, json!(p), json!(q), json!(cells)];
            node.extend(window);
            Ok(Value::Array(node))
        })
        .collect();
    nodes.map(Value::Array)
}

/// `graph` in `frame`, with the operations its calls refer to, as a library entry.
pub(super) fn program_json(graph: &ProgramGraph, frame: &Frame) -> Result<Value, String> {
    let operations: Result<Vec<Value>, String> =
        graph.operations.iter().map(operation_json).collect();
    Ok(json!({
        "frame": {"data": frame.data, "constants": frame.constants},
        "nodes": node_json(graph, frame)?,
        "operations": operations?,
    }))
}

/// A promoted operation as a library entry with its `interface` (what [`super::operation_from_json`] reads).
pub fn operation_json(op: &Operation) -> Result<Value, String> {
    let mut v = program_json(&op.graph, &int_frame(op.data, &op.constants)?)?;
    v["interface"] = interface_json(&op.inputs, &op.outputs, op.steps, op.memory);
    Ok(v)
}

pub(super) fn id_of(v: &Value) -> Result<Id, String> {
    v.as_str()
        .ok_or("an id must be a string")?
        .parse()
        .map_err(|e| format!("{e:?}"))
}

/// The capabilities of `v` (`"capabilities": {ID: {"frame", "nodes", "dependencies": [ID, ...],
/// "interface"}}`; none if absent), checked whole.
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

/// A library of capabilities as JSON (read by [`capabilities`]).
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

struct Interface {
    inputs: Vec<Reg>,
    outputs: Vec<Reg>,
    steps: StepBound,
    memory: Memory,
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
