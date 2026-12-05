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
//!  "time_limit_secs": 600, "library": [ENTRY, ...]}
//! ```
//! An ENTRY is a previously acquired program as a result's `program` gives it: `{"frame": {...},
//! "nodes": [NODE, ...], "operations": [ENTRY with an interface, ...]}` (`operations`: what its calls
//! refer to, in order; none if absent; `rules` is allowed and ignored).
//! A library entry with an `"interface": {"inputs": [r, ...], "output": r, "steps": {"base": n,
//! "per_unit": n, "max": n}, "memory": "none" | "read_only"}` (`memory`: `none` if absent) is PROMOTED to an operation: the search may call it as one action
//! `dst := L<j>(args)` (`j` counts promoted entries in order), executed by its own graph with that
//! step allowance (see `qlm_program::exec`). An entry without one is offered as a block of
//! structure to copy (see [`crate::library`]).
//! `capabilities` (absent: none) holds operations by identity ([`qlm_program::capability`]); a library
//! entry `{"capability": ID}` offers one. `qlm-synth merge FILE...` makes and merges such stores.
//! `terms` (absent: the graph search) searches terms (see [`crate::enumerate`]): `{"max_applications": n,
//! "keep": "distinct" | "every", "max_terms": n, "max_bytes": n}`; the plan's expansions and steps are then the whole
//! search's, and the resulting program has its own frame.
//! `budget` (absent: as above) runs in stages on ONE account ([`crate::stages`]): `{"max_expansions": n, "max_steps": n,
//! "terms_expansions": n, "terms_steps": n}` (the last two, with `terms`: the most its stage may take), with optional
//! `select`: `{"rule": "direct" | "pair", "keep": n, "probes": n, "max_steps": n}` ([`crate::address`]) and `graph`: whether
//! the graph search follows (if absent: only without `terms`); the plan still bounds each of its queries.
//! An EXAMPLE is `{"inputs": [[register, value], ...], "memory": [..], "output": v, "budget": n,
//! "size": n}`. Operation names are the ALU's (`AluOp`'s text names). Every field is required,
//! and an unknown field is refused; limits are positive. Exceptions: `time_limit_secs` (finite, non-negative: a wall-clock cancellation; the expansion and step budgets are the
//! deterministic limits) and `plan.call_slots`
//! (calls remembered per query, [`crate::cache`]; 0 if absent; changes no outcome), `library` (none if absent). The result gives the program as an ENTRY (nodes, frame,
//! operations), as rule text when it has no calls (`null` otherwise), every query, and timings. A
//! call is written with op `L<j>`: two arguments as `a` and `b`, any other number as the list `a`
//! with `b` null.

use crate::address::{Cut, Rule, Select};
use crate::budget::{Meter, Spent};
use crate::enumerate::{Keep, TermAcquisition, TermPlan, TermStatus};
use crate::library::Entry;
use crate::refine::{Acquisition, Plan};
use crate::search::{Order, Status};
use crate::stages::{Report, Stages};
use crate::task::{check_limits, Example, Frame, Task, Vocabulary, MAX_REGISTERS};
use qlm_alu::{AluOp, BigInt, Limits};
use qlm_program::capability::{Capability, Id, Library};
use qlm_program::graph::{
    Action, Call, Control, GraphError, GraphNode, Memory, Next, Operation, ProgramGraph, StepBound,
};
use qlm_step::{Instr, Operand};
use qlm_store::Reg;
use serde_json::{json, Value};
use std::time::Duration;

/// The most calls a request may ask to remember (a limit of the engine).
pub const MAX_CALL_SLOTS: usize = 1 << 26;

/// The most bytes a request may ask a term search to hold (a limit of the engine).
pub const MAX_TERM_BYTES: u64 = 1 << 36;

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub task: Task,
    pub initial: Vec<Example>,
    pub pool: Vec<Example>,
    pub plan: Plan,
    pub time_limit: Option<Duration>,
    /// Previously acquired programs offered as blocks (`"library"` entries without an interface).
    pub library: Vec<Entry>,
    /// Previously acquired programs promoted to operations (entries with an interface).
    pub operations: Vec<Operation>,
    /// Search terms instead of program graphs (`"terms"`), and the account it draws on.
    pub terms: Option<(TermPlan, Meter)>,
    /// Run in stages on one account (`"budget"`).
    pub stages: Option<(Stages, Meter)>,
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("missing field `{key}`"))
}

/// Refuses any field of the object `v` that is not in `known`.
fn only(v: &Value, what: &str, known: &[&str]) -> Result<(), String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))?;
    match o.keys().find(|k| !known.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown field `{k}`")),
        None => Ok(()),
    }
}

/// A limit: a positive integer.
fn limit(v: &Value, key: &str) -> Result<u64, String> {
    match uint(v, key)? {
        0 => Err(format!("`{key}` must be positive")),
        n => Ok(n),
    }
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
    only(
        v,
        "example",
        &["inputs", "memory", "output", "budget", "size"],
    )?;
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
    only(
        v,
        "request",
        &[
            "frame",
            "ops",
            "read",
            "output",
            "initial",
            "pool",
            "plan",
            "time_limit_secs",
            "library",
            "capabilities",
            "terms",
            "budget",
            "select",
            "graph",
        ],
    )?;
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
        frame: frame(field(v, "frame")?)?,
        vocabulary: Vocabulary {
            ops,
            read: field(v, "read")?
                .as_bool()
                .ok_or("`read` must be a boolean")?,
        },
        output: uint(v, "output")? as usize,
    };
    task.validate().map_err(|e| format!("{e:?}"))?;
    let p = field(v, "plan")?;
    only(
        p,
        "plan",
        &[
            "max_nodes",
            "max_expansions_per_query",
            "max_steps_per_query",
            "max_rounds",
            "result_bits",
            "work_bits",
            "order",
            "call_slots",
        ],
    )?;
    let plan = Plan {
        max_nodes: limit(p, "max_nodes")? as usize,
        max_expansions_per_query: limit(p, "max_expansions_per_query")?,
        max_steps_per_query: limit(p, "max_steps_per_query")?,
        max_rounds: limit(p, "max_rounds")? as usize,
        limits: Limits::bounded(limit(p, "result_bits")?, limit(p, "work_bits")?),
        call_slots: match p.get("call_slots") {
            None => 0,
            Some(_) => usize::try_from(uint(p, "call_slots")?)
                .ok()
                .filter(|n| *n <= MAX_CALL_SLOTS)
                .ok_or("`call_slots` is too large")?,
        },
        order: match field(p, "order")?.as_str() {
            Some("halt_first") => Order::HaltFirst,
            Some("reuse_first") => Order::ReuseFirst,
            _ => return Err("`order` must be \"halt_first\" or \"reuse_first\"".into()),
        },
    };
    check_limits(plan.limits).map_err(|e| format!("`result_bits`, `work_bits`: {e:?}"))?;
    let time_limit = v
        .get("time_limit_secs")
        .map(|t| {
            t.as_f64()
                .and_then(|s| Duration::try_from_secs_f64(s).ok())
                .ok_or("`time_limit_secs` must be a finite, non-negative number")
        })
        .transpose()?;
    let (mut library, mut operations) = (Vec::new(), Vec::new());
    let store = capabilities(v)?;
    if let Some(l) = v.get("library") {
        for e in l.as_array().ok_or("`library` must be an array")? {
            if let Some(id) = e.get("capability") {
                only(e, "library entry", &["capability"])?;
                let id = id_of(id)?;
                operations.push(store.get(id).map_err(|e| format!("{e:?}"))?);
                continue;
            }
            match e.get("interface") {
                None => library.push(entry(e)?),
                Some(i) => operations.push(operation(e, i)?),
            }
        }
    }
    let terms = v.get("terms").map(|t| terms(t, &plan)).transpose()?;
    if terms.is_some() && !library.is_empty() {
        return Err("a term search takes no blocks: every library entry needs an interface".into());
    }
    let stages = v
        .get("budget")
        .map(|b| stages(v, b, &plan, terms.map(|t| t.0)))
        .transpose()?;
    match &stages {
        None if v.get("select").is_some() || v.get("graph").is_some() => {
            return Err("`select` and `graph` need a `budget`".into())
        }
        Some(_) if !library.is_empty() => {
            return Err("stages take no blocks: every library entry needs an interface".into())
        }
        _ => {}
    }
    let (initial, pool) = (examples(v, "initial")?, examples(v, "pool")?);
    task.check_all(&initial, &pool)
        .map_err(|e| format!("{e:?}"))?;
    Ok(Request {
        task,
        initial,
        pool,
        plan,
        time_limit,
        library,
        operations,
        terms,
        stages,
    })
}

fn stages(
    v: &Value,
    b: &Value,
    plan: &Plan,
    terms: Option<TermPlan>,
) -> Result<(Stages, Meter), String> {
    only(
        b,
        "budget",
        &[
            "max_expansions",
            "max_steps",
            "terms_expansions",
            "terms_steps",
        ],
    )?;
    let select = match v.get("select") {
        None => None,
        Some(s) => {
            only(s, "select", &["rule", "keep", "probes", "max_steps"])?;
            Some(Select {
                rule: match field(s, "rule")?.as_str() {
                    Some("direct") => Rule::Direct,
                    Some("pair") => Rule::Pair,
                    _ => return Err("`rule` must be \"direct\" or \"pair\"".into()),
                },
                keep: limit(s, "keep")? as usize,
                probes: limit(s, "probes")? as usize,
                max_steps: limit(s, "max_steps")?,
                call_slots: plan.call_slots,
            })
        }
    };
    let terms = match terms {
        None => None,
        Some(t) => Some((t, limit(b, "terms_expansions")?, limit(b, "terms_steps")?)),
    };
    let graph = match v.get("graph").map(Value::as_bool) {
        None => terms.is_none(),
        Some(Some(g)) => g,
        Some(None) => return Err("`graph` must be a boolean".into()),
    };
    let stages = Stages {
        select,
        terms,
        graph: graph.then_some(*plan),
    };
    let meter = Meter::new(limit(b, "max_expansions")?, limit(b, "max_steps")?);
    Ok((stages, meter))
}

/// The result of a staged acquisition as JSON; `program` in its own frame.
pub fn report_json(r: &Report, meter: &Meter, secs: f64) -> Result<Value, String> {
    let program = (r.program.as_ref())
        .map(|p| program_json(&p.graph, &p.frame))
        .transpose()?;
    Ok(json!({
        "found": program.is_some(),
        "program": program,
        "offered": r.offered,
        "selection": r.selection.as_ref().map(|s| json!({
            "scores": s.scores, "probes": s.probes, "expansions": s.expansions, "steps": s.steps,
            "cut": s.cut.map(|c| match c {
                Cut::Allowance => "allowance",
                Cut::Meter(Spent::Expansions) => "expansions",
                Cut::Meter(Spent::Steps) => "steps",
            })})),
        "terms": r.terms.as_ref().map(|t| json!({
            "status": term_status(t.status), "examples_used": t.examples_used.len(),
            "expansions": t.queries.iter().map(|q| q.expansions).sum::<u64>(),
            "steps": t.queries.iter().map(|q| q.steps).sum::<u64>(),
            "queries": term_queries(t)})),
        "graph": r.graph.as_ref().map(|g| json!({
            "status": g.queries.last().map(|q| status(q.status)),
            "examples_used": g.examples_used.len(), "queries": graph_queries(g)})),
        "expansions": meter.expansions,
        "steps": meter.work.used,
        "secs": secs,
    }))
}

fn term_queries(a: &TermAcquisition) -> Vec<Value> {
    (a.queries.iter())
        .map(|q| {
            json!({
        "applications": q.applications, "examples": q.examples, "status": term_status(q.status),
        "kept": q.kept, "bytes": q.bytes, "expansions": q.expansions, "steps": q.steps,
        "calls": q.calls.calls, "call_hits": q.calls.hits, "steps_saved": q.calls.saved})
        })
        .collect()
}

fn graph_queries(a: &Acquisition) -> Vec<Value> {
    (a.queries.iter()).map(|q| json!({
        "nodes": q.nodes, "examples": q.examples, "status": status(q.status),
        "expansions": q.stats.expansions, "steps": q.stats.steps,
        "calls": q.stats.calls.calls, "call_hits": q.stats.calls.hits, "steps_saved": q.stats.calls.saved})).collect()
}

/// The plan of a term search: its own limits, and `plan`'s for the rest (the expansions and steps of
/// ONE query are here the whole search's).
fn terms(v: &Value, plan: &Plan) -> Result<(TermPlan, Meter), String> {
    only(
        v,
        "terms",
        &["max_applications", "keep", "max_terms", "max_bytes"],
    )?;
    let t = TermPlan {
        max_applications: limit(v, "max_applications")? as usize,
        keep: match field(v, "keep")?.as_str() {
            Some("every") => Keep::Every,
            Some("distinct") => Keep::Distinct,
            _ => return Err("`keep` must be \"every\" or \"distinct\"".into()),
        },
        max_terms: limit(v, "max_terms")? as usize,
        max_bytes: limit(v, "max_bytes")?.min(MAX_TERM_BYTES) as usize,
        max_rounds: plan.max_rounds,
        limits: plan.limits,
        call_slots: plan.call_slots,
    };
    let meter = Meter::new(plan.max_expansions_per_query, plan.max_steps_per_query);
    Ok((t, meter))
}

fn term_status(s: TermStatus) -> &'static str {
    match s {
        TermStatus::Found => "found",
        TermStatus::Exhausted => "exhausted",
        TermStatus::Spent(Spent::Expansions) => "out_of_budget: expansions",
        TermStatus::Spent(Spent::Steps) => "out_of_budget: steps",
        TermStatus::Full => "out_of_budget: terms kept",
        TermStatus::Rounds => "out_of_budget: rounds",
        TermStatus::Cancelled => "cancelled",
        TermStatus::Disagreed => "disagreed",
    }
}

/// The result of a term acquisition as JSON: `program` as for any acquisition, in its own frame.
pub fn term_result_json(a: &TermAcquisition, meter: &Meter, secs: f64) -> Result<Value, String> {
    let program = (a.program.as_ref())
        .map(|p| program_json(&p.graph, &p.frame))
        .transpose()?;
    Ok(json!({
        "found": program.is_some(),
        "status": term_status(a.status),
        "program": program,
        "examples_used": a.examples_used.len(),
        "expansions": meter.expansions,
        "steps": meter.work.used,
        "queries": term_queries(a),
        "secs": secs,
    }))
}

fn frame(v: &Value) -> Result<Frame, String> {
    only(v, "frame", &["data", "constants"])?;
    Ok(Frame {
        data: uint(v, "data")? as usize,
        constants: ints(field(v, "constants")?, "constants")?,
    })
}

/// A library entry (see the module documentation), nodes as [`node_json`] writes them.
fn entry(v: &Value) -> Result<Entry, String> {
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
        &["inputs", "output", "steps", "memory"],
    )?;
    let steps = field(interface, "steps")?;
    only(steps, "steps", &["base", "per_unit", "max"])?;
    Ok(Interface {
        inputs: regs(field(interface, "inputs")?, "inputs")?,
        output: Reg(uint(interface, "output")? as usize),
        steps: StepBound {
            base: uint(steps, "base")?,
            per_unit: uint(steps, "per_unit")?,
            max: limit(steps, "max")?,
        },
        memory: match interface.get("memory").map(Value::as_str) {
            None | Some(Some("none")) => Memory::None,
            Some(Some("read_only")) => Memory::ReadOnly,
            Some(_) => return Err("`memory` must be \"none\" or \"read_only\"".into()),
        },
    })
}

/// A promoted library entry (see the module documentation).
fn operation(v: &Value, interface: &Value) -> Result<Operation, String> {
    let Entry { graph, frame } = entry(v)?;
    let i = interface_of(interface)?;
    let op = Operation {
        graph,
        data: frame.data,
        constants: frame.constants.iter().map(|&c| int_value(c)).collect(),
        inputs: i.inputs,
        output: i.output,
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
            let (dst, p, q) = (r(&f[1])?, r(&f[4])?, r(&f[5])?);
            let name = f[0].as_str().ok_or("op must be a string")?;
            let call = name
                .strip_prefix('L')
                .filter(|j| !j.is_empty() && j.bytes().all(|c| c.is_ascii_digit()));
            let action = match name {
                "LOAD" if f[2] == f[3] => Action::Instr(Instr::Read {
                    dst,
                    addr: Operand::Reg(r(&f[2])?),
                }),
                "LOAD" => return Err("LOAD has one address: a and b must be equal".to_string()),
                _ if call.is_some() => Action::Call(Call {
                    operation: call.and_then(|j| j.parse().ok()).ok_or("bad call")?,
                    dst,
                    args: match &f[2] {
                        Value::Array(list) if f[3].is_null() => {
                            list.iter().map(r).collect::<Result<_, _>>()?
                        }
                        _ => vec![r(&f[2])?, r(&f[3])?],
                    },
                }),
                name => Action::Instr(Instr::Apply {
                    op: name
                        .parse::<AluOp>()
                        .map_err(|_| format!("unknown operation {name}"))?,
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
/// constant register with itself whose three cells are `t` (the same behaviour); `READ` is written
/// as op `LOAD` with `b` = `a`.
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
            let (op, dst, a, b) = match &n.action {
                Action::Instr(Instr::Apply { op, dst, args }) if args.len() == 2 => {
                    (op.name().to_string(), dst.0, reg(&args[0])?, reg(&args[1])?)
                }
                Action::Instr(Instr::Read { dst, addr }) => {
                    ("LOAD".to_string(), dst.0, reg(addr)?, reg(addr)?)
                }
                Action::Call(c) => {
                    let args: Vec<usize> = c.args.iter().map(|r| r.0).collect();
                    let (a, b) = match args[..] {
                        [x, y] => (json!(x), json!(y)),
                        _ => (json!(args), Value::Null),
                    };
                    (format!("L{}", c.operation), c.dst.0, a, b)
                }
                Action::Instr(other) => {
                    return Err(format!("an instruction with no JSON form: {other}"))
                }
            };
            let (p, q, cells) = match &n.control {
                Control::Always(t) => (c0, c0, [*t; 3]),
                Control::Compare { a, b, cells } => (a.0, b.0, *cells),
            };
            Ok(json!([
                op,
                dst,
                a,
                b,
                p,
                q,
                cells.iter().map(|t| target(*t)).collect::<Vec<_>>()
            ]))
        })
        .collect();
    nodes.map(Value::Array)
}

/// `graph` in `frame`, with the operations its calls refer to, as a library entry.
fn program_json(graph: &ProgramGraph, frame: &Frame) -> Result<Value, String> {
    let operations: Result<Vec<Value>, String> =
        graph.operations.iter().map(operation_json).collect();
    Ok(json!({
        "frame": {"data": frame.data, "constants": frame.constants},
        "nodes": node_json(graph, frame)?,
        "operations": operations?,
    }))
}

fn operation_json(op: &Operation) -> Result<Value, String> {
    let mut v = program_json(&op.graph, &int_frame(op.data, &op.constants)?)?;
    v["interface"] = interface_json(&op.inputs, op.output, op.steps, op.memory);
    Ok(v)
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
pub fn result_json(task: &Task, a: &Acquisition, secs: f64) -> Result<Value, String> {
    let program = match &a.program {
        None => None,
        Some(g) => {
            let mut v = program_json(g, &task.frame)?;
            v["rules"] = match g.to_rules() {
                Ok(rules) => json!(rules.iter().map(ToString::to_string).collect::<Vec<_>>()),
                Err(GraphError::HasCalls(_)) => Value::Null,
                Err(e) => return Err(format!("{e:?}")),
            };
            Some(v)
        }
    };
    Ok(json!({
        "found": program.is_some(),
        "program": program,
        "examples_used": a.examples_used.len(),
        "queries": graph_queries(a),
        "secs": secs,
    }))
}

fn id_of(v: &Value) -> Result<Id, String> {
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
                output: i.output,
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
            "interface": interface_json(&c.inputs, c.output, c.steps, c.memory),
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
    output: Reg,
    steps: StepBound,
    memory: Memory,
}

fn interface_json(inputs: &[Reg], output: Reg, steps: StepBound, memory: Memory) -> Value {
    json!({
        "inputs": inputs.iter().map(|r| r.0).collect::<Vec<_>>(),
        "output": output.0,
        "steps": {"base": steps.base, "per_unit": steps.per_unit, "max": steps.max},
        "memory": match memory { Memory::None => "none", Memory::ReadOnly => "read_only" },
    })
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
