//! Explicit definition-scoped withdrawal survives reacquisition.
//! Qualifications reset at refit. Standing changes only by explicit intervention.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
const SUSPENSIONS: Id = 9;
#[derive(Default)]
pub(super) struct Prior {
    pub previous: BTreeSet<Id>,
    pub blocked: BTreeMap<Id, Vec<Id>>,
}
fn ancestors(g: &Graph, s: Id) -> Result<Vec<Id>> {
    let mut ids = vec![s];
    let mut at = s;
    loop {
        let deps = dependencies(g, at)?;
        match deps.as_slice() {
            [] if at != s => break,
            [parent] if ids.len() <= 3 => {
                at = *parent;
                ids.push(at);
            }
            _ => return Err("bad suspension lineage".into()),
        }
    }
    if ids.len() < 3 || ids[1].checked_add(30) != Some(s) {
        return Err("invalid suspension".into());
    }
    let mut prev = 0;
    let mut lags = BTreeSet::new();
    for &id in ids[1..].iter().rev() {
        let [lag, op] = fields(g, id, "Definition")?;
        if !(1..=3).contains(&lag)
            || !lags.insert(lag)
            || !learner::OPS.contains(&op)
            || key(
                prev,
                learner::Use {
                    lag: lag as usize,
                    op,
                },
            ) != id
        {
            return Err("suspension identity".into());
        }
        prev = id;
    }
    Ok(ids)
}

pub(super) fn suspended(g: &Graph) -> Result<Vec<Id>> {
    let inputs = dependencies(g, 5)?;
    if inputs == [1, 6, 7, 8] {
        return Ok(vec![]);
    }
    if inputs != [1, 6, 7, 8, SUSPENSIONS] || text(g, SUSPENSIONS, "Suspended")? != "definition" {
        return Err("bad standing references".into());
    }
    let ids = dependencies(g, SUSPENSIONS)?;
    if ids.is_empty() || ids.len() > 256 || ids.windows(2).any(|v| v[0] >= v[1]) {
        return Err("bad suspended set".into());
    }
    let plan = dependencies(g, PLAN)?;
    for &id in &ids {
        if flag(g, id, "Standing")? || plan.contains(&(ancestors(g, id)?[1] + 4)) {
            return Err("invalid dormant authority".into());
        }
    }
    Ok(ids)
}

pub(super) fn prior_nodes(g: &Graph) -> Result<Prior> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![PLAN];
    while let Some(id) = stack.pop() {
        if id == 1 || !seen.insert(id) {
            continue;
        }
        if seen.len() > 2048 {
            return Err("oversize plan".into());
        }
        stack.extend(dependencies(g, id)?);
    }
    let mut denied = suspended(g)?;
    for x in dependencies(g, PLAN)? {
        if g.get(x).map_err(err)?.record.label != "Execute" {
            continue;
        }
        let s = *dependencies(g, x)?.get(3).ok_or("no standing")?;
        if !flag(g, s, "Standing")? {
            denied.push(s)
        }
    }
    let mut blocked = BTreeMap::new();
    for id in denied {
        blocked.insert(id, ancestors(g, id)?);
    }
    Ok(Prior {
        previous: seen,
        blocked,
    })
}
pub(super) fn carry(
    e: &mut Vec<Edit>,
    old: Prior,
    used: &mut BTreeSet<Id>,
    rule: &str,
    start: usize,
) -> Result<()> {
    let mut deps = vec![1, 6, 7, 8];
    let mut dormant = vec![];
    for (id, refs) in old.blocked {
        if !used.contains(&id) {
            dormant.push(id);
            used.extend(refs);
        }
    }
    if dormant.len() > 256 {
        return Err("suspension budget exceeded".into());
    }
    if !dormant.is_empty() {
        put(
            e,
            SUSPENSIONS,
            "Suspended",
            Field::Text("definition"),
            &dormant,
        )?;
        deps.push(SUSPENSIONS);
        used.insert(SUSPENSIONS);
    }
    if deps.len() > 4 {
        let mut update = vec![];
        put(&mut update, 5, "TrainingRule", Field::Text(rule), &deps)?;
        e.splice(start..start + 2, update);
    }
    used.insert(5);
    for &id in old.previous.difference(used) {
        e.push(Edit::SetRow(id, vec![]));
        e.push(Edit::RemoveNode(id));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    fn fixture() -> (PathBuf, Limits, Model) {
        let folder = std::env::temp_dir().join(format!(
            "research-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&folder).unwrap();
        let path = folder.join("test.db");
        let docs = include_str!("../../../../examples/data/lesson.txt")
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let l = Limits {
            max_stories: 200,
            max_tokens: 20000,
            max_steps: 0,
            max_evidence: 0,
        };
        let m = Model::train(&path, &docs, &l, &|| false, &|_| {}).unwrap();
        (path, l, m)
    }
    #[test]
    fn damaged_execution_graphs_fail_closed() {
        for broken in ["cut", "duplicate", "permission", "nan", "orphan"] {
            let (path, l, m) = fixture();
            let (mut repo, store, tip) = repo(&path).unwrap();
            let g = Graph::open(&store, tip).unwrap();
            let mut plan = dependencies(&g, PLAN).unwrap();
            let op = plan[1];
            let mut deps = dependencies(&g, op).unwrap();
            let mut edits = vec![];
            match broken {
                "cut" => {
                    deps.pop();
                    put(&mut edits, op, "Execute", Field::Text("and"), &deps).unwrap();
                }
                "duplicate" => {
                    plan[1] = plan[0];
                    put(&mut edits, PLAN, "Plan", Field::Text("address-v1"), &plan).unwrap();
                }
                "permission" => {
                    put(&mut edits, deps[3], "Standing", Field::Uint(2), &deps[..1]).unwrap()
                }
                "nan" => {
                    assert!(Body::new(
                        "Interpolation",
                        deps[4],
                        &[("value", Field::Float(f64::NAN))]
                    )
                    .is_err());
                    put(
                        &mut edits,
                        deps[4],
                        "Interpolation",
                        Field::Text("NaN"),
                        &[deps[0] + 1],
                    )
                    .unwrap()
                }
                _ => put(&mut edits, deps[1], "Qualified", Field::Bool(true), &[]).unwrap(),
            }
            let c = commit(&store, &[tip], &edits).unwrap();
            let invalid = repo.publish(BRANCH, &c, &[]).unwrap();
            drop(repo);
            assert!(
                Model::open(&path, Some(&hex(invalid)), &l).is_err(),
                "{broken}"
            );
            assert!(Model::open(&path, Some(&m.pin()), &l).is_ok());
        }
    }
}
