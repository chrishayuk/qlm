//! A Plan names ordered Execute nodes. Their input edges determine authority.
use super::*;
use crate::learner::{Allocation, Choice, Policy, Rule, Use};
use std::collections::BTreeSet;
pub(super) const PLAN: Id = 4;
const RULE: &str = FIRST_ADDRESS_RULE;
const SCHEMA: &str = "address-v1";
const VERSION: &str = env!("CARGO_PKG_VERSION");
// Base 64 encodes the ordered operand prefix, with 128 role slots per definition.
pub(super) fn key(parent: Id, u: Use) -> Id {
    let p = if parent == 0 { 64 } else { parent / 128 };
    128 * (p * 64 + 16 * u.lag as u64 + u.op as u64)
}
pub(super) fn exact(g: &Graph, id: Id, expected: &[Id]) -> Result<()> {
    if dependencies(g, id)? != expected {
        return Err(format!("wrong dependencies at {id}"));
    }
    Ok(())
}
fn operands(lag: usize, op: u8) -> [(&'static str, Field<'static>); 2] {
    [
        ("lag", Field::Uint(lag as u64)),
        ("operation", Field::Uint(op.into())),
    ]
}
pub(super) fn fields(g: &Graph, id: Id, label: &str) -> Result<[u8; 2]> {
    let r = g.get(id).map_err(err)?.record;
    let operand = |name| match r.get(name) {
        Some(Field::Uint(v)) => u8::try_from(v).map_err(err),
        _ => Err(format!("invalid {label} operand")),
    };
    let (lag, op) = (operand("lag")?, operand("operation")?);
    exact_body(g, id, label, &operands(lag.into(), op))?;
    Ok([lag, op])
}
pub(super) fn flag(g: &Graph, id: Id, label: &str) -> Result<bool> {
    match value(g, id, label)? {
        Field::Bool(v) => Ok(v),
        _ => Err("invalid permission".into()),
    }
}
fn scalar(g: &Graph, id: Id, label: &str) -> Result<f64> {
    match value(g, id, label)? {
        Field::Float(v) => Ok(v),
        _ => Err("invalid scalar".into()),
    }
}
fn count(g: &Graph, id: Id, label: &str) -> Result<usize> {
    match value(g, id, label)? {
        Field::Uint(v) => v.try_into().map_err(err),
        _ => Err("invalid count".into()),
    }
}
fn partition(
    start: usize,
    fit_end: usize,
    check_end: usize,
    end: usize,
) -> [(&'static str, Field<'static>); 4] {
    [
        ("start", Field::Uint(start as u64)),
        ("first_end", Field::Uint(fit_end as u64)),
        ("second_end", Field::Uint(check_end as u64)),
        ("end", Field::Uint(end as u64)),
    ]
}
fn extension(n: usize) -> [(&'static str, Field<'static>); 4] {
    let split = learner::partition(n);
    partition(0, split, split + (n - split) * 3 / 5, n)
}
fn allocation(edits: &mut Vec<Edit>, id: Id, a: Allocation, proof: Id) -> Result<()> {
    put(
        edits,
        id,
        "Allocation",
        Field::Text("frequency-mix"),
        &[id + 1, id + 2, id + 3, id + 4],
    )?;
    put(edits, id + 1, "Background", Field::Float(a.bg), &[proof])?;
    put(edits, id + 2, "Pooling", Field::Bool(a.pool), &[proof])?;
    put(edits, id + 3, "Local", Field::Bool(a.local), &[proof])?;
    put(
        edits,
        id + 4,
        "Interpolation",
        Field::Float(a.weight),
        &[proof],
    )
}
fn read_alloc(g: &Graph, id: Id, proof: Id) -> Result<Allocation> {
    exact(g, id, &[id + 1, id + 2, id + 3, id + 4])?;
    if text(g, id, "Allocation")? != "frequency-mix" {
        return Err("bad allocation".into());
    }
    for i in 1..=4 {
        exact(g, id + i, &[proof])?
    }
    Ok(Allocation {
        bg: scalar(g, id + 1, "Background")?,
        pool: flag(g, id + 2, "Pooling")?,
        local: flag(g, id + 3, "Local")?,
        weight: scalar(g, id + 4, "Interpolation")?,
    })
}
fn stats(e: &mut Vec<Edit>, id: Id, labels: &[(&str, f64)]) -> Result<()> {
    for (i, (l, value)) in labels.iter().enumerate() {
        put(e, id + i as u64, l, Field::Float(*value), &[])?;
    }
    Ok(())
}
fn counts(e: &mut Vec<Edit>, id: Id, labels: &[(&str, u64)]) -> Result<()> {
    for (i, (l, value)) in labels.iter().enumerate() {
        put(e, id + i as u64, l, Field::Uint(*value), &[])?;
    }
    Ok(())
}
pub(super) fn write_plan(
    e: &mut Vec<Edit>,
    a: &Choice,
    f: &Policy,
    n: usize,
    previous: Option<retention::Prior>,
) -> Result<()> {
    learner::validate_plan(f)?;
    if !a.approved || f.first.op != a.op {
        return Err("first address disagrees with qualification".into());
    }
    let old = previous.unwrap_or_default();
    let mut plan = vec![];
    let mut prev = 0;
    let mut used = BTreeSet::new();
    let start = e.len();

    put(e, 5, "TrainingRule", Field::Text(RULE), &[1, 6, 7, 8])?;
    put(e, 6, "Trainer", Field::Text(VERSION), &[])?;
    put_fields(e, 7, "DirectionSplit", &partition(0, 60, 72, 80), &[1])?;
    put_fields(e, 8, "ExtensionSplit", &extension(n), &[1])?;
    for i in 0..=f.rules.len() {
        let u = if i == 0 {
            f.first
        } else {
            f.rules[i - 1].prog[i]
        };
        let k = key(prev, u);
        put_fields(
            e,
            k,
            "Definition",
            &operands(u.lag, u.op),
            if prev == 0 {
                &[]
            } else {
                std::slice::from_ref(&prev)
            },
        )?;
        let mut why = vec![k, 5, if i == 0 { 7 } else { 8 }, k + 10, k + 11];
        let approved = if i == 0 {
            stats(
                e,
                k + 10,
                &[
                    ("SearchGain", a.gain),
                    ("CheckGain", a.qualification),
                    ("TrialWeight", a.weight),
                ],
            )?;
            counts(
                e,
                k + 13,
                &[
                    ("SearchN", a.search_n),
                    ("CheckN", a.private_n),
                    ("Inspections", a.rows),
                    ("Trials", a.trials),
                    ("View", a.view as u64),
                ],
            )?;
            why.extend(k + 12..=k + 17);
            stats(
                e,
                k + 18,
                &[("AllocationGain", f.gain), ("AllocationCheck", f.check)],
            )?;
            counts(
                e,
                k + 20,
                &[
                    ("AllocationSearchN", f.cases[0] as u64),
                    ("AllocationCheckN", f.cases[1] as u64),
                ],
            )?;
            put_fields(
                e,
                k + 22,
                "AllocationEvidence",
                &[],
                &[k, 8, k + 18, k + 19, k + 20, k + 21],
            )?;
            allocation(e, k + 24, f.proposed, k + 22)?;
            put(
                e,
                k + 23,
                "AllocationAccepted",
                Field::Bool(f.accepted),
                &[k + 22, k + 24],
            )?;
            allocation(e, k + 5, learner::RAW, k + 22)?;
            put(
                e,
                k + 29,
                "SelectAllocation",
                Field::Text("if"),
                &[k + 23, k + 24, k + 5],
            )?;
            a.approved
        } else {
            let r = &f.rules[i - 1];
            stats(
                e,
                k + 10,
                &[
                    ("SearchGain", r.gain),
                    ("CheckGain", r.check),
                    ("FirstGain", r.first_gain),
                ],
            )?;
            counts(e, k + 13, &[("Inspections", r.scans)])?;
            why.extend([k + 12, k + 13, prev + 4]);
            for (j, (v, d, c)) in r.offers.iter().enumerate() {
                let slot = k + 32 + 3 * j as u64;
                put_fields(
                    e,
                    slot,
                    "Offer",
                    &operands(v.lag, v.op),
                    &[prev, slot + 1, slot + 2],
                )?;
                stats(e, slot + 1, &[("SearchGain", *d), ("CheckGain", *c)])?;
                why.push(slot);
            }
            put(e, k + 5, "Interpolation", Field::Float(r.weight), &[k + 1])?;
            r.active
        };
        put_fields(e, k + 1, "Evidence", &[], &why)?;
        put(e, k + 2, "Qualified", Field::Bool(approved), &[k + 1])?;
        put(e, k + 3, "Promoted", Field::Bool(approved), &[k, k + 2])?;
        put(
            e,
            k + 30,
            "Standing",
            Field::Bool(!old.blocked.contains_key(&(k + 30))),
            &[k],
        )?;
        let mut inputs = vec![k, k + 2, k + 3, k + 30, if i == 0 { k + 29 } else { k + 5 }];
        if prev != 0 {
            inputs.push(prev + 4)
        }
        put(e, k + 4, "Execute", Field::Text("and"), &inputs)?;
        plan.push(k + 4);
        prev = k;
    }
    put(e, PLAN, "Plan", Field::Text(SCHEMA), &plan)?;
    for edit in &e[start..] {
        if let Edit::PutNode(k, _) = edit {
            if !used.insert(*k) {
                return Err("duplicate id".into());
            }
        }
    }
    retention::carry(e, old, &mut used, RULE, start)
}
pub(super) fn resolve(g: &Graph) -> Result<(Policy, bool)> {
    let list = dependencies(g, PLAN)?;
    if text(g, PLAN, "Plan")? != SCHEMA
        || !(2..=3).contains(&list.len())
        || text(g, 5, "TrainingRule")? != RULE
    {
        return Err("wrong schema or plan".into());
    }
    retention::suspended(g)?;
    exact(g, 6, &[])?;
    if text(g, 6, "Trainer")?.is_empty() {
        return Err("missing trainer version".into());
    }
    exact_body(g, 7, "DirectionSplit", &partition(0, 60, 72, 80))?;
    let n = dependencies(g, 1)?.len();
    if n < 100 {
        return Err("short training".into());
    }
    exact_body(g, 8, "ExtensionSplit", &extension(n))?;
    exact(g, 7, &[1])?;
    exact(g, 8, &[1])?;
    let mut prev = 0;
    let mut prog = vec![];
    let mut rules = vec![];
    let mut allowed = BTreeSet::new();
    let mut enabled = false;
    for (i, x) in list.iter().enumerate() {
        let deps = dependencies(g, *x)?;
        let [k, q, p, s, w, prior @ ..] = deps.as_slice() else {
            return Err("missing execution inputs".into());
        };
        let k = *k;
        let [lag, op] = fields(g, k, "Definition")?;
        let u = Use {
            lag: lag as usize,
            op,
        };
        if k != key(prev, u)
            || *x != k + 4
            || [*q, *p, *s, *w] != [k + 2, k + 3, k + 30, if i == 0 { k + 29 } else { k + 5 }]
            || text(g, *x, "Execute")? != "and"
            || if prev == 0 {
                !prior.is_empty()
            } else {
                prior != [prev + 4]
            }
        {
            return Err("broken execution".into());
        }
        exact(
            g,
            k,
            if prev == 0 {
                &[]
            } else {
                std::slice::from_ref(&prev)
            },
        )?;
        exact(g, *q, &[k + 1])?;
        exact(g, *p, &[k, *q])?;
        exact(g, *s, &[k])?;
        let qualified = flag(g, *q, "Qualified")?;
        let promoted = flag(g, *p, "Promoted")?;
        let standing = flag(g, *s, "Standing")?;
        if i == 1 {
            enabled = standing
        }
        let active = qualified && promoted && standing && prior.iter().all(|z| allowed.contains(z));
        if active {
            allowed.insert(*x);
        }
        exact_body(g, k + 1, "Evidence", &[])?;
        let why = dependencies(g, k + 1)?;
        prog.push(u);
        if prev == 0 {
            if !active {
                return Err("direct unavailable".into());
            }
            exact(
                g,
                k + 1,
                &[
                    k,
                    5,
                    7,
                    k + 10,
                    k + 11,
                    k + 12,
                    k + 13,
                    k + 14,
                    k + 15,
                    k + 16,
                    k + 17,
                ],
            )?;
            for (i, label) in ["SearchGain", "CheckGain", "TrialWeight"]
                .iter()
                .enumerate()
            {
                scalar(g, k + 10 + i as u64, label)?;
            }
            for (i, label) in ["SearchN", "CheckN", "Inspections", "Trials", "View"]
                .iter()
                .enumerate()
            {
                count(g, k + 13 + i as u64, label)?;
            }
            exact_body(g, k + 22, "AllocationEvidence", &[])?;
            exact(g, k + 22, &[k, 8, k + 18, k + 19, k + 20, k + 21])?;
            exact(g, k + 23, &[k + 22, k + 24])?;
            flag(g, k + 23, "AllocationAccepted")?;
        } else {
            exact(g, *w, &[k + 1])?;
            if !why.starts_with(&[k, 5, 8, k + 10, k + 11, k + 12, k + 13, prev + 4])
                || !(9..=32).contains(&why.len())
            {
                return Err("offer evidence".into());
            }
            let mut offers = vec![];
            for (j, &slot) in why[8..].iter().enumerate() {
                if slot != k + 32 + 3 * j as u64 {
                    return Err("bad offer".into());
                }
                exact(g, slot, &[prev, slot + 1, slot + 2])?;
                let [lag, op] = fields(g, slot, "Offer")?;
                offers.push((
                    Use {
                        lag: lag as usize,
                        op,
                    },
                    scalar(g, slot + 1, "SearchGain")?,
                    scalar(g, slot + 2, "CheckGain")?,
                ))
            }
            if !offers
                .iter()
                .map(|o| o.0)
                .eq(learner::extensions(&prog[..i]))
            {
                return Err("inconsistent offer evidence".into());
            }
            rules.push(Rule {
                prog: prog.clone(),
                weight: scalar(g, *w, "Interpolation")?,
                gain: scalar(g, k + 10, "SearchGain")?,
                check: scalar(g, k + 11, "CheckGain")?,
                active: qualified,
                executable: active,
                candidates: offers.len(),
                offers,
                first_gain: scalar(g, k + 12, "FirstGain")?,
                scans: count(g, k + 13, "Inspections")? as u64,
            });
        }
        prev = k;
    }
    let k = key(0, prog[0]);
    let [gate, yes, no]: [Id; 3] = dependencies(g, k + 29)?
        .try_into()
        .map_err(|_| "allocation switch")?;
    if [gate, yes, no] != [k + 23, k + 24, k + 5] || text(g, k + 29, "SelectAllocation")? != "if" {
        return Err("missing allocation dependency".into());
    }
    let proposed = read_alloc(g, yes, k + 22)?;
    let fallback = read_alloc(g, no, k + 22)?;
    for a in [proposed, fallback] {
        if !learner::weight_allowed(a.weight) || ![0., 0.5, 1.].contains(&a.bg) {
            return Err("invalid stored allocation".into());
        }
    }
    let accepted = flag(g, gate, "AllocationAccepted")?;
    let allocation = if accepted { proposed } else { fallback };
    let f = Policy {
        first: prog[0],
        allocation,
        accepted,
        proposed,
        gain: scalar(g, k + 18, "AllocationGain")?,
        check: scalar(g, k + 19, "AllocationCheck")?,
        rules,
        cases: [
            count(g, k + 20, "AllocationSearchN")?,
            count(g, k + 21, "AllocationCheckN")?,
        ],
    };
    learner::validate_plan(&f)?;
    Ok((f, enabled))
}
