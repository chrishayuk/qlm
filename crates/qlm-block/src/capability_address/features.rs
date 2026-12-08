//! The state features the capability address reads, in named **families** (data: a table names the families it was
//! fitted with, and reads exactly those at inference). Every feature is **index-free and value-free**: no input
//! position, node id or raw value is ever a feature, only counts, kinds and relations between values, so a feature
//! is unchanged when the inputs are renamed or their values change within the same relations.
//!
//! | family | features |
//! |---|---|
//! | `inputs.count` | `n:<k>`: the inputs carrying a value (constants excluded), capped at 8 |
//! | `inputs.relations` | per input, `in:zero` / `in:positive` / `in:negative` / `in:bool` / `in:ratio` / `in:other`; per input pair (in input order), `pair:eq` / `pair:lt` / `pair:gt` (or `pair:none` when not comparable) |
//! | `constants.count` | `c:<k>`: the declared constants, capped at 8 |
//! | `state` | [`crate::invoke::state_features_of`] over the derivation's inputs and its own Results |
//! | `goal` | the goal node's kind, `goal:kind=<kind>`, and its declared type: `goal:attr=<name>` for each attribute of the allow-list [`GOAL_ATTRIBUTES`] it carries (the NAME, never a value); `goal:none` without a goal |
//! | `derivation.depth` | `depth:<k>`: steps applied so far, capped at 8 |
//! | `derivation.prev_op` | `prev:none`, or the previous step's kind and content id, `prev:<kind>:<id>` |
//! | `derivation.prev_reads` | what the previous step read, by reference kind: `prev_reads:input` / `constant` / `step` / `state` |
//! | `derivation.last_relations` | the previous step's (first) Result: its sign or kind (`last:zero`, ...), and its relation to the inputs, `last:above_inputs` / `last:below_inputs` / `last:equals_input` / `last:within_inputs` |
//!
//! **The goal is read through an allow-list.** Only the goal's kind and the attributes named in [`GOAL_ATTRIBUTES`]
//! (its declared type) are features. Any other attribute on the goal (`value`, `candidate`, a caller's own) is never
//! read, not even its presence: a training caller who writes the answer's `value` on the goal would otherwise leak
//! that an answer is present into the features.
//!
//! The transition `prev_op > op` and repetition (the same op as the previous step) need no separate feature: the
//! table is a conditional count per capability, so P(`prev:<a>` | capability b) IS the transition count a → b.

use crate::invoke::{is_constant, state_features_of};
use crate::quantity::graph::QuantityTypes;
use qlm_alu::Value;
use qlm_program::template::{Kind, Ref, TemplateStep};
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::cmp::Ordering;

/// The goal attributes the `goal` family reads (by name, never by value): the goal's declared type. Every other
/// attribute of the goal is ignored.
pub const GOAL_ATTRIBUTES: &[&str] = &["type"];

/// Every family, in the order features are emitted.
pub const FAMILIES: &[&str] = &[
    "inputs.count",
    "inputs.relations",
    "constants.count",
    "state",
    "goal",
    "derivation.depth",
    "derivation.prev_op",
    "derivation.prev_reads",
    "derivation.last_relations",
];

/// The families that read only the inputs, constants and goal (no partial derivation): the control the partial
/// features are measured against.
pub const INPUT_FAMILIES: &[&str] = &[
    "inputs.count",
    "inputs.relations",
    "constants.count",
    "goal",
];

/// The feature prefixes each family emits (a record's feature must belong to one of the table's families).
fn prefixes(family: &str) -> &'static [&'static str] {
    match family {
        "inputs.count" => &["n:"],
        "inputs.relations" => &["in:", "pair:"],
        "constants.count" => &["c:"],
        "state" => &["state:"],
        "goal" => &["goal:"],
        "derivation.depth" => &["depth:"],
        "derivation.prev_op" => &["prev:"],
        "derivation.prev_reads" => &["prev_reads:"],
        "derivation.last_relations" => &["last:"],
        _ => &[],
    }
}

/// Checks a family list: known names, none twice, at least one. Returns them in [`FAMILIES`] order.
pub fn check_families(families: &[String]) -> Result<Vec<String>, String> {
    if families.is_empty() {
        return Err("no feature families".into());
    }
    for (i, f) in families.iter().enumerate() {
        if !FAMILIES.contains(&f.as_str()) {
            return Err(format!(
                "unknown feature family {f:?} (known: {FAMILIES:?})"
            ));
        }
        if families[..i].contains(f) {
            return Err(format!("feature family {f:?} given twice"));
        }
    }
    Ok((FAMILIES.iter())
        .filter(|f| families.iter().any(|x| x == *f))
        .map(|f| f.to_string())
        .collect())
}

/// Whether `feature` is one a family of `families` emits (to project records onto fewer families).
pub fn feature_in_families(feature: &str, families: &[String]) -> bool {
    (families.iter()).any(|f| prefixes(f).iter().any(|p| feature.starts_with(p)))
}

/// The state the address reads: a derivation (the cycle's inputs and constants, its steps so far and their
/// Results) and the goal. For a whole graph with no derivation, `steps` is empty and `results` holds the graph's
/// Result nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct StateView<'a> {
    pub inputs: &'a [NodeId],
    pub constants: &'a [NodeId],
    /// The steps applied so far, in order.
    pub steps: &'a [TemplateStep],
    /// The derivation's Results so far, in step order (per step, its Results).
    pub results: &'a [Vec<NodeId>],
    pub goal: Option<NodeId>,
}

fn sign(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "bool",
        Value::Int(_) | Value::Rat(_) => match v.numeric_cmp(&Value::int(0)) {
            Some(Ordering::Equal) => "zero",
            Some(Ordering::Greater) => "positive",
            Some(Ordering::Less) => "negative",
            None => "other",
        },
        _ => "other",
    }
}

fn relation(a: &Value, b: &Value) -> &'static str {
    match a.numeric_cmp(b) {
        Some(Ordering::Equal) => "eq",
        Some(Ordering::Less) => "lt",
        Some(Ordering::Greater) => "gt",
        None => "none",
    }
}

/// The features of `view` in `families` (checked by [`check_families`]; an unknown family emits nothing), in family
/// order, a repeated relation repeated (a bag).
pub fn capability_features(
    g: &Graph,
    t: &QuantityTypes,
    view: &StateView,
    families: &[String],
) -> Vec<String> {
    let has = |f: &str| families.iter().any(|x| x == f);
    let value = |n: NodeId| g.attr(n, t.value);
    // the problem's inputs carrying a value (constants given as inputs are constants)
    let inputs: Vec<NodeId> = (view.inputs.iter().copied())
        .filter(|&n| value(n).is_some() && !is_constant(g, n))
        .collect();
    let vals: Vec<&Value> = inputs.iter().filter_map(|&n| value(n)).collect();
    let results: Vec<NodeId> = view.results.iter().flatten().copied().collect();
    let mut out = Vec::new();
    if has("inputs.count") {
        out.push(format!("n:{}", inputs.len().min(8)));
    }
    if has("inputs.relations") {
        for v in &vals {
            out.push(format!(
                "in:{}",
                match v {
                    Value::Rat(_) => "ratio",
                    _ => sign(v),
                }
            ));
        }
        for i in 0..vals.len() {
            for j in i + 1..vals.len() {
                out.push(format!("pair:{}", relation(vals[i], vals[j])));
            }
        }
    }
    if has("constants.count") {
        let declared =
            view.constants.len() + (view.inputs.iter()).filter(|&&n| is_constant(g, n)).count();
        out.push(format!("c:{}", declared.min(8)));
    }
    if has("state") {
        out.extend(state_features_of(g, t, &inputs, &results));
    }
    if has("goal") {
        match view.goal.and_then(|n| g.kind(n).map(|k| (n, k))) {
            None => out.push("goal:none".into()),
            Some((n, k)) => {
                out.push(format!("goal:kind={}", format!("{k:?}").to_lowercase()));
                for name in GOAL_ATTRIBUTES {
                    if (g.types.get(name)).is_some_and(|ty| g.attr(n, ty).is_some()) {
                        out.push(format!("goal:attr={name}"));
                    }
                }
            }
        }
    }
    let prev = view.steps.last();
    if has("derivation.depth") {
        out.push(format!("depth:{}", view.steps.len().min(8)));
    }
    if has("derivation.prev_op") {
        out.push(match prev {
            None => "prev:none".into(),
            Some(s) => format!("prev:{}:{}", kind_name(s.kind), s.op),
        });
    }
    if has("derivation.prev_reads") {
        if let Some(s) = prev {
            let mut kinds: Vec<&str> = (s.operands.iter())
                .map(|r| match r {
                    Ref::Input(_) => "input",
                    Ref::Constant(_) => "constant",
                    Ref::Step { .. } => "step",
                    Ref::State { .. } => "state",
                })
                .collect();
            kinds.sort_unstable();
            kinds.dedup();
            out.extend(kinds.into_iter().map(|k| format!("prev_reads:{k}")));
        }
    }
    if has("derivation.last_relations") {
        let last = (view.results.last())
            .and_then(|r| r.first())
            .and_then(|&n| value(n));
        if let Some(v) = last {
            out.push(format!("last:{}", sign(v)));
            let rel: Vec<&str> = vals.iter().map(|x| relation(v, x)).collect();
            if !rel.is_empty() && !rel.contains(&"none") {
                out.push(
                    if rel.contains(&"eq") {
                        "last:equals_input"
                    } else if rel.iter().all(|r| *r == "gt") {
                        "last:above_inputs"
                    } else if rel.iter().all(|r| *r == "lt") {
                        "last:below_inputs"
                    } else {
                        "last:within_inputs"
                    }
                    .into(),
                );
            }
        }
    }
    out
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Invoke => "invoke",
        Kind::Effect => "effect",
        Kind::Dense => "dense",
    }
}
