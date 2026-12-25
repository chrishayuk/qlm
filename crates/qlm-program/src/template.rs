//! Derivation templates: what a cycle derivation applied, to what, as data that replays on fresh inputs.
//!
//! A [`Template`] is a list of steps. Each step names its kind (an acquired capability called on operands, a
//! semantic effect, or a statistical dense map), the content id of what it applied, and its operands as references
//! RELATIVE to the derivation ([`Ref`]): the cycle's `k`-th input, its `c`-th constant, an earlier step's output, or
//! an entity's state at a version. The cycle driver (`qlm_block::cycle`) writes templates; `qlm_synth::compose`
//! compiles an invoke-only one into a program. This module knows no task and executes nothing.
//!
//! **Identity.**
//! - A **step's content id** is SHA-256 over [`TEMPLATE_SEMANTICS`], the kind, the op's content id and its operands,
//!   where an operand that reads an earlier step (a Result, or a state version that step wrote) is replaced by that
//!   step's own content id and the output's index. So a step's id names *what* it computes from the inputs and
//!   constants, not when it was applied.
//! - A **template id** is SHA-256 over [`TEMPLATE_SEMANTICS`] and the SORTED list of its steps' content ids. Two
//!   derivations that apply the same steps in different orders (independent steps swapped) have one template id;
//!   repeated steps with identical content also have the same step id. Their consumers can name different
//!   occurrences without changing the template id. Retain the references for replay and editing.
//! - Both are **relative to the constants**: `Ref::Constant(c)` is hashed by its index `c`, not by the value the
//!   cycle's `c`-th constant holds. So `add(x, c0)` over constants `[1]` and over `[2]` is one template id; the
//!   pair (template id, constant values) names what a derivation computes. A promotion records both
//!   (`qlm_synth::compose::Provenance::constants`). Template ids are deliberately left index-based: the cycle
//!   driver's deduplication of derivations within one cycle (one set of constants) relies on them.
//!
//! **JSON form** ([`Template::to_json`], [`Template::from_json`]): a list of steps `{"kind": "invoke" | "effect" |
//! "dense", "op": ID, "operands": [REF, ...]}`, a REF being `{"input": k}`, `{"constant": c}`, `{"step": j,
//! "output": o}` or `{"state": e, "version": "initial" | {"step": j, "output": o}}`. It is the form
//! `qlm.capabilities.run_cycle` returns, so research can hand a template back to the engine unchanged.

use crate::capability::Id;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

/// The version of what a step's and a template's content mean. Part of every id.
pub const TEMPLATE_SEMANTICS: &str = "qlm-cycle/template/1";

/// The kind of a step, in the fixed order ties break by: Invoke < Effect < Dense.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// An acquired capability called on bound operands.
    Invoke,
    /// A semantic effect applied to entities' state.
    Effect,
    /// A statistical (dense) map from one dense type to another.
    Dense,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Invoke, Kind::Effect, Kind::Dense];
    /// The kind's index into per-kind arrays (`[invoke, effect, dense]`).
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Invoke => "invoke",
            Kind::Effect => "effect",
            Kind::Dense => "dense",
        }
    }
    pub fn from_name(s: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// Which version of an entity's state a step read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Version {
    /// The entity's current state when the cycle started (possibly none).
    Initial,
    /// The state node written as output `output` of step `step` of the same derivation.
    Step { step: usize, output: usize },
}

/// An operand of a step, relative to its derivation. Templates are written in these, so a template replays on
/// fresh inputs and constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ref {
    /// The cycle's `k`-th input node.
    Input(usize),
    /// The cycle's `c`-th constant node.
    Constant(usize),
    /// Output `output` of step `step` of the same derivation, in the step kind's declared output order (Invoke and
    /// Dense: one output, 0; Effect: an update's new state nodes in role order, `Keep` roles omitted, or a query's
    /// one Result).
    Step { step: usize, output: usize },
    /// The state of the entity that is input `entity`, at `version`.
    State { entity: usize, version: Version },
}

impl Ref {
    /// The earlier step of the same derivation the reference reads, if any.
    pub fn step(&self) -> Option<usize> {
        match *self {
            Ref::Step { step, .. }
            | Ref::State {
                version: Version::Step { step, .. },
                ..
            } => Some(step),
            _ => None,
        }
    }

    /// Whether the reference reads a Result of its own derivation (a step's result, or a state version a step
    /// wrote).
    pub fn is_own_result(&self) -> bool {
        matches!(
            self,
            Ref::Step { .. }
                | Ref::State {
                    version: Version::Step { .. },
                    ..
                }
        )
    }
}

/// One step of a template: what was applied, to what.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TemplateStep {
    pub kind: Kind,
    /// The capability's, effect's or dense map's content id.
    pub op: Id,
    pub operands: Vec<Ref>,
}

/// A derivation's steps, in the order applied. Its identity is [`template_id`] (order-free).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Template {
    pub steps: Vec<TemplateStep>,
}

/// SHA-256 over a semantics tag and length-prefixed fields: the content hashing of templates, and of other
/// content-addressed data that is not a program (a dense map).
pub struct ContentHasher(Sha256);

impl ContentHasher {
    pub fn new(tag: &str) -> ContentHasher {
        let mut h = ContentHasher(Sha256::new());
        h.text(tag);
        h
    }
    pub fn n(&mut self, n: u64) {
        self.0.update(n.to_le_bytes());
    }
    pub fn text(&mut self, s: &str) {
        self.n(s.len() as u64);
        self.0.update(s.as_bytes());
    }
    pub fn id(&mut self, id: Id) {
        self.0.update(id.bytes());
    }
    pub fn f64(&mut self, x: f64) {
        self.0.update(x.to_bits().to_le_bytes());
    }
    pub fn finish(self) -> Id {
        Id::from_digest(self.0.finalize().into())
    }
}

/// A step reference to a step the derivation does not have: step `step` of a derivation of `depth` steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DanglingStep {
    pub step: usize,
    pub depth: usize,
}

impl std::fmt::Display for DanglingStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a reference to step {} of a derivation of {}",
            self.step, self.depth
        )
    }
}

impl std::error::Error for DanglingStep {}

/// The content id of a step of `kind` applying `op` to `operands`, `earlier(j)` giving the content id of step `j`
/// of the same derivation (`None`: it has no step `j`, refused, `depth` naming the derivation's length).
pub fn step_id(
    kind: Kind,
    op: Id,
    operands: &[Ref],
    earlier: impl Fn(usize) -> Option<Id>,
    depth: usize,
) -> Result<Id, DanglingStep> {
    let mut h = ContentHasher::new(TEMPLATE_SEMANTICS);
    h.text("step");
    h.n(kind.index() as u64);
    h.id(op);
    h.n(operands.len() as u64);
    let step = |j: usize| earlier(j).ok_or(DanglingStep { step: j, depth });
    for r in operands {
        match *r {
            Ref::Input(k) => {
                h.n(0);
                h.n(k as u64);
            }
            Ref::Constant(c) => {
                h.n(1);
                h.n(c as u64);
            }
            Ref::Step { step: j, output } => {
                h.n(2);
                h.id(step(j)?);
                h.n(output as u64);
            }
            Ref::State {
                entity,
                version: Version::Initial,
            } => {
                h.n(3);
                h.n(entity as u64);
            }
            Ref::State {
                entity,
                version: Version::Step { step: j, output },
            } => {
                h.n(4);
                h.n(entity as u64);
                h.id(step(j)?);
                h.n(output as u64);
            }
        }
    }
    Ok(h.finish())
}

/// The id of the template made of steps with these content ids (in any order).
pub fn template_id(contents: &[Id]) -> Id {
    let mut sorted = contents.to_vec();
    sorted.sort();
    let mut h = ContentHasher::new(TEMPLATE_SEMANTICS);
    h.text("template");
    h.n(sorted.len() as u64);
    for c in sorted {
        h.id(c);
    }
    h.finish()
}

impl Template {
    /// Every step's content id, in step order (a step reading a later or missing step is refused).
    pub fn step_ids(&self) -> Result<Vec<Id>, DanglingStep> {
        let mut ids: Vec<Id> = Vec::with_capacity(self.steps.len());
        for s in &self.steps {
            let id = step_id(
                s.kind,
                s.op,
                &s.operands,
                |j| ids.get(j).copied(),
                ids.len(),
            )?;
            ids.push(id);
        }
        Ok(ids)
    }

    /// The template's id ([`template_id`] of its steps' content ids): the id the cycle driver reports for it.
    pub fn id(&self) -> Result<Id, DanglingStep> {
        Ok(template_id(&self.step_ids()?))
    }

    /// The JSON form (see the module documentation).
    pub fn to_json(&self) -> Value {
        let pair = |step: usize, output: usize| json!({"step": step, "output": output});
        let r = |r: &Ref| match *r {
            Ref::Input(k) => json!({"input": k}),
            Ref::Constant(c) => json!({"constant": c}),
            Ref::Step { step, output } => pair(step, output),
            Ref::State { entity, version } => json!({"state": entity, "version": match version {
                Version::Initial => json!("initial"),
                Version::Step { step, output } => pair(step, output),
            }}),
        };
        Value::Array(
            (self.steps.iter())
                .map(|s| {
                    json!({"kind": s.kind.name(), "op": s.op.to_string(),
                           "operands": s.operands.iter().map(r).collect::<Vec<_>>()})
                })
                .collect(),
        )
    }

    /// Reads the JSON form. Every field is required and an unknown field is refused; ranges are not checked here
    /// (a reference to a missing step is refused by whoever resolves it).
    pub fn from_json(v: &Value) -> Result<Template, String> {
        let steps = v.as_array().ok_or("a template is a list of steps")?;
        let steps = (steps.iter().enumerate())
            .map(|(i, s)| step_json(s).map_err(|e| format!("template step {i}: {e}")))
            .collect::<Result<_, _>>()?;
        Ok(Template { steps })
    }
}

fn object<'a>(v: &'a Value, known: &[&str]) -> Result<&'a Map<String, Value>, String> {
    let o = v.as_object().ok_or("an object is required")?;
    if let Some(k) = o.keys().find(|k| !known.contains(&k.as_str())) {
        return Err(format!("unknown field `{k}`"));
    }
    if let Some(k) = known.iter().find(|k| !o.contains_key(**k)) {
        return Err(format!("missing field `{k}`"));
    }
    Ok(o)
}

fn index(v: &Value, what: &str) -> Result<usize, String> {
    (v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(format!("`{what}` must be a non-negative integer"))
}

fn step_output(v: &Value) -> Result<(usize, usize), String> {
    let o = object(v, &["step", "output"])?;
    Ok((index(&o["step"], "step")?, index(&o["output"], "output")?))
}

fn ref_json(v: &Value) -> Result<Ref, String> {
    let o = v.as_object().ok_or("an operand is an object")?;
    if o.contains_key("input") {
        return Ok(Ref::Input(index(
            &object(v, &["input"])?["input"],
            "input",
        )?));
    }
    if o.contains_key("constant") {
        let c = &object(v, &["constant"])?["constant"];
        return Ok(Ref::Constant(index(c, "constant")?));
    }
    if o.contains_key("state") {
        let o = object(v, &["state", "version"])?;
        let version = match &o["version"] {
            Value::String(s) if s == "initial" => Version::Initial,
            w => {
                let (step, output) = step_output(w)?;
                Version::Step { step, output }
            }
        };
        let entity = index(&o["state"], "state")?;
        return Ok(Ref::State { entity, version });
    }
    let (step, output) = step_output(v)?;
    Ok(Ref::Step { step, output })
}

fn step_json(v: &Value) -> Result<TemplateStep, String> {
    let o = object(v, &["kind", "op", "operands"])?;
    let name = o["kind"].as_str().ok_or("`kind` must be text")?;
    let kind = Kind::from_name(name).ok_or(format!("unknown kind `{name}`"))?;
    let op = (o["op"].as_str().ok_or("`op` must be an id")?)
        .parse()
        .map_err(|_| "`op` is not an id (64 lowercase hex digits)".to_string())?;
    let operands = (o["operands"]
        .as_array()
        .ok_or("`operands` must be a list")?)
    .iter()
    .map(ref_json)
    .collect::<Result<_, _>>()?;
    Ok(TemplateStep { kind, op, operands })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(b: u8) -> Id {
        Id::from_digest([b; 32])
    }

    fn sample() -> Template {
        let s = |kind, op, operands| TemplateStep { kind, op, operands };
        Template {
            steps: vec![
                s(Kind::Invoke, id(1), vec![Ref::Input(0), Ref::Constant(0)]),
                s(
                    Kind::Effect,
                    id(2),
                    vec![
                        Ref::State {
                            entity: 1,
                            version: Version::Initial,
                        },
                        Ref::Step { step: 0, output: 0 },
                    ],
                ),
                s(
                    Kind::Dense,
                    id(3),
                    vec![Ref::State {
                        entity: 1,
                        version: Version::Step { step: 1, output: 0 },
                    }],
                ),
            ],
        }
    }

    #[test]
    fn the_json_form_round_trips() {
        let t = sample();
        let v = t.to_json();
        assert_eq!(v[0]["operands"][1], json!({"constant": 0}));
        assert_eq!(
            v[1]["operands"][0],
            json!({"state": 1, "version": "initial"})
        );
        assert_eq!(Template::from_json(&v).unwrap(), t);
    }

    #[test]
    fn malformed_json_is_refused_by_name() {
        let bad = |v: Value| Template::from_json(&v).unwrap_err();
        assert!(bad(json!({})).contains("list of steps"));
        let op = id(1).to_string();
        assert!(bad(json!([{"kind": "magic", "op": op, "operands": []}])).contains("unknown kind"));
        assert!(bad(json!([{"kind": "invoke", "op": "zz", "operands": []}])).contains("not an id"));
        assert!(bad(json!([{"kind": "invoke", "op": op}])).contains("missing field `operands`"));
        let extra = json!([{"kind": "invoke", "op": op, "operands": [{"input": 0, "x": 1}]}]);
        assert!(bad(extra).contains("unknown field `x`"));
        let neg = json!([{"kind": "invoke", "op": op, "operands": [{"input": -1}]}]);
        assert!(bad(neg).contains("non-negative"));
    }

    #[test]
    fn ids_are_order_free_and_refuse_forward_references() {
        let t = sample();
        let ids = t.step_ids().unwrap();
        assert_eq!(t.id().unwrap(), template_id(&[ids[2], ids[0], ids[1]]));
        let mut fwd = t.clone();
        fwd.steps[0].operands[0] = Ref::Step { step: 2, output: 0 };
        let e = fwd.id().unwrap_err();
        assert_eq!(e, DanglingStep { step: 2, depth: 0 });
        assert_eq!(e.to_string(), "a reference to step 2 of a derivation of 0");
    }
}
