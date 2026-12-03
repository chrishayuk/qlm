//! The JSON interface: an acquisition request in, its result out. Used by the `qlm-synth` binary
//! so that experiments (for example the Python research layer) drive the engine without
//! re-implementing it.
//!
//! Request:
//! ```json
//! {"frame": {"data": 3, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
//!  "initial": [EXAMPLE, ...], "pool": [EXAMPLE, ...],
//!  "plan": {"max_nodes": 4, "max_expansions_per_query": 100000000,
//!           "max_steps_per_query": 10000000000, "max_rounds": 10,
//!           "result_bits": 4096, "work_bits": 8192, "order": "reuse_first"},
//!  "time_limit_secs": 600, "library": [{"frame": {...}, "nodes": [NODE, ...]}, ...]}
//! ```
//! A library entry with an `"interface": {"inputs": [r, ...], "output": r, "steps": {"base": n,
//! "per_unit": n, "max": n}}` is PROMOTED to an operation: the search may call it as one action
//! `dst := L<j>(args)` (`j` counts promoted entries in order), executed by its own graph with that
//! step allowance (see `qlm_program::exec`). An entry without one is offered as a block of
//! structure to copy (see [`crate::library`]).
//! An EXAMPLE is `{"inputs": [[register, value], ...], "memory": [..], "output": v, "budget": n,
//! "size": n}`. Operation names are the ALU's (`AluOp`'s text names). Every field is required
//! except `time_limit_secs` (a wall-clock cancellation; the expansion and step budgets are the
//! deterministic limits) and `library` (previously acquired programs, as a result's `program.nodes` with their
//! frame; none if absent). The result gives the program as nodes (a call is written with op
//! `L<j>`, its arguments as `a` and `b`), as rule text when it has no calls, every query, and
//! timings.

use crate::library::Entry;
use crate::refine::{Acquisition, Plan};
use crate::search::{Order, Status};
use crate::task::{Example, Frame, Task, Vocabulary};
use qlm_alu::{AluOp, BigInt, Limits};
use qlm_program::graph::{
    Action, Call, Control, GraphNode, Next, Operation, ProgramGraph, StepBound,
};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use serde_json::{json, Value};

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub task: Task,
    pub initial: Vec<Example>,
    pub pool: Vec<Example>,
    pub plan: Plan,
    pub time_limit_secs: Option<f64>,
    /// Previously acquired programs offered as blocks (`"library"` entries without an interface).
    pub library: Vec<Entry>,
    /// Previously acquired programs promoted to operations (entries with an interface).
    pub operations: Vec<Operation>,
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("missing field `{key}`"))
}

fn uint(v: &Value, key: &str) -> Result<u64, String> {
    field(v, key)?
        .as_u64()
        .ok_or_else(|| format!("`{key}` must be a non-negative integer"))
}

fn ints(v: &Value, what: &str) -> Result<Vec<i64>, String> {
    let items = v
        .as_array()
        .ok_or_else(|| format!("`{what}` must be an array"))?;
    items
        .iter()
        .map(|x| {
            x.as_i64()
                .ok_or_else(|| format!("`{what}` holds a non-integer"))
        })
        .collect()
}

fn example(v: &Value) -> Result<Example, String> {
    let inputs = field(v, "inputs")?
        .as_array()
        .ok_or("`inputs` must be an array")?
        .iter()
        .map(|p| match ints(p, "input pair")?.as_slice() {
            [r, x] if *r >= 0 => Ok((*r as usize, *x)),
            _ => Err("an input is [register, value]".to_string()),
        })
        .collect::<Result<_, _>>()?;
    let output = field(v, "output")?
        .as_i64()
        .ok_or("`output` must be an integer")?;
    Ok(Example {
        inputs,
        memory: ints(field(v, "memory")?, "memory")?,
        output,
        budget: uint(v, "budget")?,
        size: uint(v, "size")?,
    })
}

fn examples(v: &Value, key: &str) -> Result<Vec<Example>, String> {
    field(v, key)?
        .as_array()
        .ok_or(format!("`{key}` must be an array"))?
        .iter()
        .map(example)
        .collect()
}

/// Parses a request.
pub fn parse_request(v: &Value) -> Result<Request, String> {
    let frame = field(v, "frame")?;
    let ops = field(v, "ops")?
        .as_array()
        .ok_or("`ops` must be an array")?
        .iter()
        .map(|o| {
            o.as_str()
                .and_then(|s| s.parse::<AluOp>().ok())
                .ok_or(format!("unknown operation {o}"))
        })
        .collect::<Result<_, _>>()?;
    let task = Task {
        frame: Frame {
            data: uint(frame, "data")? as usize,
            constants: ints(field(frame, "constants")?, "constants")?,
        },
        vocabulary: Vocabulary {
            ops,
            read: field(v, "read")?
                .as_bool()
                .ok_or("`read` must be a boolean")?,
        },
        output: uint(v, "output")? as usize,
    };
    let p = field(v, "plan")?;
    let plan = Plan {
        max_nodes: uint(p, "max_nodes")? as usize,
        max_expansions_per_query: uint(p, "max_expansions_per_query")?,
        max_steps_per_query: uint(p, "max_steps_per_query")?,
        max_rounds: uint(p, "max_rounds")? as usize,
        limits: Limits::bounded(uint(p, "result_bits")?, uint(p, "work_bits")?),
        order: match field(p, "order")?.as_str() {
            Some("halt_first") => Order::HaltFirst,
            Some("reuse_first") => Order::ReuseFirst,
            _ => return Err("`order` must be \"halt_first\" or \"reuse_first\"".into()),
        },
    };
    let time_limit_secs = v.get("time_limit_secs").and_then(Value::as_f64);
    let (mut library, mut operations) = (Vec::new(), Vec::new());
    if let Some(l) = v.get("library") {
        for e in l.as_array().ok_or("`library` must be an array")? {
            match e.get("interface") {
                None => library.push(entry(e)?),
                Some(i) => operations.push(operation(e, i)?),
            }
        }
    }
    Ok(Request {
        task,
        initial: examples(v, "initial")?,
        pool: examples(v, "pool")?,
        plan,
        time_limit_secs,
        library,
        operations,
    })
}

fn frame(v: &Value) -> Result<Frame, String> {
    Ok(Frame {
        data: uint(v, "data")? as usize,
        constants: ints(field(v, "constants")?, "constants")?,
    })
}

/// A library entry: `{"frame": {...}, "nodes": [NODE, ...]}`, nodes as [`node_json`] writes them.
fn entry(v: &Value) -> Result<Entry, String> {
    let nodes = parse_nodes(field(v, "nodes")?)?;
    let graph = ProgramGraph::new(nodes);
    graph
        .validate()
        .map_err(|e| format!("library entry: {e:?}"))?;
    Ok(Entry {
        graph,
        frame: frame(field(v, "frame")?)?,
    })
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

/// A promoted library entry (see the module documentation).
fn operation(v: &Value, interface: &Value) -> Result<Operation, String> {
    let Entry { graph, frame } = entry(v)?;
    let steps = field(interface, "steps")?;
    let op = Operation {
        graph,
        data: frame.data,
        constants: frame
            .constants
            .iter()
            .map(|&c| qlm_alu::Value::Int(BigInt::from(c)))
            .collect(),
        inputs: regs(field(interface, "inputs")?, "inputs")?,
        output: Reg(uint(interface, "output")? as usize),
        steps: StepBound {
            base: uint(steps, "base")?,
            per_unit: uint(steps, "per_unit")?,
            max: uint(steps, "max")?,
        },
    };
    if op.inputs.is_empty() || op.inputs.len() > 2 {
        return Err("an operation takes one or two arguments".into());
    }
    if !op.is_valid() {
        return Err("library operation: an interface register is not a data register".into());
    }
    Ok(op)
}

/// Parses nodes written by [`node_json`] (the inverse, for register operands).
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
                .filter(|f| f.len() == 7)
                .ok_or("a node is [op, dst, a, b, p, q, cells]")?;
            let (dst, a, b, p, q) = (r(&f[1])?, r(&f[2])?, r(&f[3])?, r(&f[4])?, r(&f[5])?);
            let name = f[0].as_str().ok_or("op must be a string")?;
            let call = name
                .strip_prefix('L')
                .filter(|j| !j.is_empty() && j.bytes().all(|c| c.is_ascii_digit()));
            let action = match name {
                "LOAD" => Action::Instr(Instr::Read {
                    dst,
                    addr: Operand::Reg(a),
                }),
                _ if call.is_some() => Action::Call(Call {
                    operation: call.and_then(|j| j.parse().ok()).ok_or("bad call")?,
                    dst,
                    args: vec![a, b],
                }),
                name => Action::Instr(Instr::Apply {
                    op: name
                        .parse::<AluOp>()
                        .map_err(|_| format!("unknown operation {name}"))?,
                    dst,
                    args: vec![Operand::Reg(a), Operand::Reg(b)],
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

fn reg(o: &Operand) -> Value {
    match o {
        Operand::Reg(r) => json!(r.0),
        Operand::Lit(v) => json!(v.to_string()),
    }
}

/// A node as `[op, dst, a, b, p, q, [lt, eq, gt]]`: targets are node indices, the number of
/// nodes for HALT, or null for an empty cell. `Always(t)` is written as a comparison of the first
/// constant register with itself whose three cells are `t` (the same behaviour); `READ` is written
/// as op `LOAD` with `b` = `a`.
pub fn node_json(graph: &ProgramGraph, task: &Task) -> Value {
    let k = graph.nodes.len();
    let target = |t: Option<Next>| match t {
        None => Value::Null,
        Some(Next::Halt) => json!(k),
        Some(Next::Node(j)) => json!(j),
    };
    let c0 = task.frame.data;
    Value::Array(
        graph
            .nodes
            .iter()
            .map(|n| {
                let (op, dst, a, b) = match &n.action {
                    Action::Instr(Instr::Apply { op, dst, args }) => {
                        (op.name().to_string(), dst.0, reg(&args[0]), reg(&args[1]))
                    }
                    Action::Instr(Instr::Read { dst, addr }) => {
                        ("LOAD".to_string(), dst.0, reg(addr), reg(addr))
                    }
                    Action::Call(c) => (
                        format!("L{}", c.operation),
                        c.dst.0,
                        json!(c.args[0].0),
                        json!(c.args[c.args.len() - 1].0),
                    ),
                    Action::Instr(other) => {
                        ("?".to_string(), 0, json!(other.to_string()), Value::Null)
                    }
                };
                let (p, q, cells) = match &n.control {
                    Control::Always(t) => (c0, c0, [*t; 3]),
                    Control::Compare { a, b, cells } => (a.0, b.0, *cells),
                };
                json!([
                    op,
                    dst,
                    a,
                    b,
                    p,
                    q,
                    cells.iter().map(|t| target(*t)).collect::<Vec<_>>()
                ])
            })
            .collect(),
    )
}

fn status(s: Status) -> &'static str {
    match s {
        Status::Found => "found",
        Status::Exhausted => "exhausted",
        Status::OutOfBudget => "out_of_budget",
        Status::Cancelled => "cancelled",
    }
}

/// The result of an acquisition as JSON.
pub fn result_json(task: &Task, a: &Acquisition, secs: f64) -> Value {
    let program = a.program.as_ref().map(|g| {
        let rules: Vec<String> = g
            .to_rules()
            .map(|r| r.iter().map(ToString::to_string).collect())
            .unwrap_or_default();
        json!({"nodes": node_json(g, task), "rules": rules})
    });
    json!({
        "found": program.is_some(),
        "program": program,
        "examples_used": a.examples_used.len(),
        "queries": a.queries.iter().map(|q| json!({
            "nodes": q.nodes, "examples": q.examples, "status": status(q.status),
            "expansions": q.stats.expansions, "steps": q.stats.steps})).collect::<Vec<_>>(),
        "secs": secs,
    })
}
