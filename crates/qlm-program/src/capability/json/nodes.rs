//! Program nodes as JSON: `[op, dst, a, b, p, q, [lt, eq, gt]]` (a call may add a window), read by
//! [`parse_nodes`] and written by [`node_json`].

use super::fields::ints;
use super::Frame;
use crate::graph::{Action, Call, Control, GraphNode, Next, ProgramGraph, WindowRegs};
use crate::step::{Instr, Operand, Target};
use crate::store::Reg;
use qlm_alu::AluOp;
use serde_json::{json, Value};

pub(super) fn regs(v: &Value, what: &str) -> Result<Vec<Reg>, String> {
    ints(v, what)?
        .into_iter()
        .map(|r| {
            usize::try_from(r)
                .map(Reg)
                .map_err(|_| format!("`{what}`: bad register"))
        })
        .collect()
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
