//! The JSON interface: an acquisition request in, its result out. Used by the `qlm-synth` binary
//! so that experiments (for example the Python research layer) drive the engine without
//! re-implementing it.
//!
//! Request:
//! ```json
//! {"frame": {"data": 3, "constants": [0, 1]}, "ops": ["ADD", "SUB"], "read": false, "output": 0,
//!  "initial": [EXAMPLE, ...], "pool": [EXAMPLE, ...],
//!  "plan": {"max_nodes": 4, "max_expansions_per_query": 100000000, "max_rounds": 10,
//!           "result_bits": 4096, "work_bits": 8192, "order": "reuse_first"},
//!  "time_limit_secs": 600}
//! ```
//! An EXAMPLE is `{"inputs": [[register, value], ...], "memory": [..], "output": v, "budget": n,
//! "size": n}`. Operation names are the ALU's (`AluOp`'s text names). Every field is required
//! except `time_limit_secs` (a wall-clock cancellation; the expansion budget is the deterministic
//! limit). The result gives the program as rule text and as nodes, every query, and timings.

use crate::refine::{Acquisition, Plan};
use crate::search::{Order, Status};
use crate::task::{Example, Frame, Task, Vocabulary};
use qlm_alu::{AluOp, Limits};
use qlm_program::graph::{Control, Next, ProgramGraph};
use qlm_step::{Instr, Operand};
use serde_json::{json, Value};

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub task: Task,
    pub initial: Vec<Example>,
    pub pool: Vec<Example>,
    pub plan: Plan,
    pub time_limit_secs: Option<f64>,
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
        max_rounds: uint(p, "max_rounds")? as usize,
        limits: Limits::bounded(uint(p, "result_bits")?, uint(p, "work_bits")?),
        order: match field(p, "order")?.as_str() {
            Some("halt_first") => Order::HaltFirst,
            Some("reuse_first") => Order::ReuseFirst,
            _ => return Err("`order` must be \"halt_first\" or \"reuse_first\"".into()),
        },
    };
    let time_limit_secs = v.get("time_limit_secs").and_then(Value::as_f64);
    Ok(Request {
        task,
        initial: examples(v, "initial")?,
        pool: examples(v, "pool")?,
        plan,
        time_limit_secs,
    })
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
                let (op, dst, a, b) = match &n.instr {
                    Instr::Apply { op, dst, args } => {
                        (op.name(), dst.0, reg(&args[0]), reg(&args[1]))
                    }
                    Instr::Read { dst, addr } => ("LOAD", dst.0, reg(addr), reg(addr)),
                    other => ("?", 0, json!(other.to_string()), Value::Null),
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
