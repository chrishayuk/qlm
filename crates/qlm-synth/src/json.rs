//! The JSON interface: an acquisition request in, its result out ([`run_request`]). Used by the
//! `qlm-synth` binary and the Python package (`qlm.capabilities.acquire`, `qlm.capabilities.merge`)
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
//! "per_unit": n, "max": n}, "memory": "none" | "read_only"}` (`memory`: `none` if absent; `"window"` for an operation that reads only relative to a window; `"outputs": [r, r, ...]` in place of `output` for several results) is PROMOTED to an operation: the search may call it as one action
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
//! "size": n}`. A task with SEVERAL outputs adds `"further_outputs": [r, ...]` to the request (the output
//! registers after `output`) and `"further_outputs": [v, ...]` to every example (their answers): a
//! program is right on an example only if every output register is right. The graph search alone takes
//! such a task. `"calls": {"several_results": bool, "windows": bool}` (absent: neither) lets the graph
//! search call operations with several results, and call with a window onto memory
//! ([`crate::space::Offer`]). `windows` may instead be an object that offers windows and restricts them
//! ([`crate::space::Windows`]): `{"declared_only": bool, "base": "any" | "constants", "stride": "any" |
//! "constants", "len": "any" | "data" | "inputs"}` (each absent: unrestricted, so `{}` is `true`;
//! `"inputs"`: the registers that the examples of `initial` and `pool` set). Programs that use them are written as `json/program.rs` describes; all
//! these fields are absent where unused. Operation names are the ALU's (`AluOp`'s text names). Every field is required,
//! and an unknown field is refused; limits are positive. Exceptions: `time_limit_secs` (finite, non-negative: a wall-clock cancellation; the expansion and step budgets are the
//! deterministic limits) and `plan.call_slots`
//! (calls remembered per query, [`crate::cache`]; 0 if absent; changes no outcome), `library` (none if absent). The result gives the program as an ENTRY (nodes, frame,
//! operations), as rule text when it has no calls (`null` otherwise), every query, and timings. The
//! result of the graph search (a request without `terms` or `budget`) also gives the size of the
//! space it searched, the candidates for one node: `"space": {"actions": n, "controls": n,
//! "blocks": n, "calls": n, "windowed_calls": n}` (`actions` counts instructions and all calls;
//! `calls` those without a window, `windowed_calls` those with one, [`Space::calls`]). A
//! call is written with op `L<j>`: two arguments as `a` and `b`, any other number as the list `a`
//! with `b` null.
//!
//! A request with an `effect` field is an effect acquisition instead (see [`crate::effect::json`]); one with a
//! `promote` field promotes a cycle template into a capability (see [`crate::compose::json`]).

use crate::address::{Cut, Rule, Select};
use crate::budget::{Meter, Spent};
use crate::enumerate::{Keep, TermAcquisition, TermPlan, TermStatus};
use crate::library::Entry;
use crate::refine::{Acquisition, Plan};
use crate::search::{Order, Status};
use crate::space::{Offer, Space, Windows};
use crate::stages::{Report, Stages};
use crate::task::{check_limits, Example, Task, Vocabulary};
use program::{entry, frame, id_of, operation, program_json};
use qlm_alu::{AluOp, Limits};
use qlm_program::graph::{GraphError, Operation};
use serde_json::{json, Value};

mod calls;
mod program;
mod run;

pub use program::{capabilities, capabilities_json, merge, node_json, operation_json, parse_nodes};
pub use run::run_request;

/// A promoted library operation (an entry with its `interface`, the form a request's `operations` use).
pub fn operation_from_json(v: &Value) -> Result<Operation, String> {
    operation(
        v,
        v.get("interface")
            .ok_or("an operation needs an `interface`")?,
    )
}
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
    /// The further forms of call the graph search may use (`"calls"`; neither if absent).
    pub offer: Offer,
    /// Which windows are offered, where they are (`"calls"."windows"` as an object; all if not).
    pub windows: Windows,
}

pub(crate) fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, String> {
    v.get(key).ok_or_else(|| format!("missing field `{key}`"))
}

/// Refuses any field of the object `v` that is not in `known`.
pub(crate) fn only(v: &Value, what: &str, known: &[&str]) -> Result<(), String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))?;
    match o.keys().find(|k| !known.contains(&k.as_str())) {
        Some(k) => Err(format!("{what}: unknown field `{k}`")),
        None => Ok(()),
    }
}

/// A limit: a positive integer.
pub(crate) fn limit(v: &Value, key: &str) -> Result<u64, String> {
    match uint(v, key)? {
        0 => Err(format!("`{key}` must be positive")),
        n => Ok(n),
    }
}

pub(crate) fn uint(v: &Value, key: &str) -> Result<u64, String> {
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
        &[
            "inputs",
            "memory",
            "output",
            "further_outputs",
            "budget",
            "size",
        ],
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
        further: match v.get("further_outputs") {
            None => Vec::new(),
            Some(f) => ints(f, "further_outputs")?,
        },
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
            "further_outputs",
            "calls",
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
        further: match v.get("further_outputs") {
            None => Vec::new(),
            Some(f) => (ints(f, "further_outputs")?.into_iter())
                .map(|r| usize::try_from(r).map_err(|_| "`further_outputs`: bad register"))
                .collect::<Result<_, _>>()?,
        },
    };
    let (offer, windows) = calls::calls(v.get("calls"))?;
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
    let windows = calls::with_inputs(windows, initial.iter().chain(&pool));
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
        offer,
        windows,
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

fn status(s: Status) -> &'static str {
    match s {
        Status::Found => "found",
        Status::Exhausted => "exhausted",
        Status::OutOfBudget => "out_of_budget",
        Status::Cancelled => "cancelled",
    }
}

/// The result of an acquisition in `space` as JSON.
pub fn result_json(
    task: &Task,
    space: &Space,
    a: &Acquisition,
    secs: f64,
) -> Result<Value, String> {
    let (calls, windowed_calls) = space.calls();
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
        "space": {"actions": space.actions.len(), "controls": space.controls.len(),
                  "blocks": space.blocks.len(), "calls": calls, "windowed_calls": windowed_calls},
        "secs": secs,
    }))
}

#[cfg(test)]
mod operation_from_json_tests {
    use super::operation_from_json;
    use serde_json::json;

    fn add_loop() -> serde_json::Value {
        // MID-CURRICULUM-001's acquired arithmetic.add, as promoted: r0 = r1 + r2, then halt
        json!({"frame": {"data": 4, "constants": [0, 1]},
               "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
               "interface": {"inputs": [1, 2], "output": 0, "memory": "none",
                             "steps": {"base": 6, "per_unit": 4, "max": 16384}}})
    }

    #[test]
    fn parses_an_operation_with_its_interface() {
        let op = operation_from_json(&add_loop()).expect("valid");
        assert_eq!(op.inputs.len(), 2);
        assert_eq!(op.outputs.len(), 1);
        let alu = qlm_alu::Alu::new(qlm_alu::Limits::bounded(4096, 8192));
        let mut work = qlm_program::exec::Work::new(1000);
        let args = [
            qlm_alu::Value::Int(7.into()),
            qlm_alu::Value::Int(12.into()),
        ];
        let out =
            qlm_program::exec::call_one(&op, &args, &alu, 1 << 16, None, &mut work).expect("runs");
        assert_eq!(out, qlm_alu::Value::Int(19.into()));
    }

    #[test]
    fn refuses_an_entry_without_interface() {
        let mut v = add_loop();
        v.as_object_mut().unwrap().remove("interface");
        assert!(operation_from_json(&v).is_err());
    }
}
