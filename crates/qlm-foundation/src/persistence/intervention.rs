//! Bounded inspection of the authority reachable from the plan. Exported data is never read back as model state.
use super::*;
use std::collections::BTreeMap;

/// A replacement value for one existing permission or allocation field.
#[derive(Clone, Copy, Debug)]
pub enum Decision {
    Flag(bool),
    Scalar(f64),
}
impl Model {
    pub fn inspect_at(path: &Path, revision: &str) -> Result<Report> {
        let (_, store, _) = repo(path)?;
        let graph = knotrail_learn::replay::reopen(&store, revision).map_err(err)?;
        let mut rows = BTreeMap::new();
        let mut todo = vec![PLAN];
        while let Some(id) = todo.pop() {
            if rows.contains_key(&id) {
                continue;
            }
            if rows.len() >= 2600 {
                return Err("inspection budget".into());
            }
            let node = graph.get(id).map_err(err)?;
            let label = node.record.label;
            let bytes = body(&graph, id, label)?;
            let reads = dependencies(&graph, id)?;
            let value = match label {
                "Observations" => json!({"digest":hex(pin(bytes)),"bytes":bytes.len()}),
                "Allocation" | "SelectAllocation" | "Plan" | "TrainingRule" | "Trainer"
                | "Execute" | "DirectionSplit" | "ExtensionSplit" => {
                    json!(std::str::from_utf8(bytes).map_err(err)?)
                }
                "SearchGain" | "CheckGain" | "FirstGain" | "AllocationGain" | "AllocationCheck"
                | "TrialWeight" | "Interpolation" | "Background" => {
                    json!(f64::from_le_bytes(bytes.try_into().map_err(err)?))
                }
                "Inspections" | "Trials" | "View" | "CheckN" | "SearchN" | "AllocationSearchN"
                | "AllocationCheckN" => json!(u64::from_le_bytes(bytes.try_into().map_err(err)?)),
                _ => json!(bytes),
            };
            todo.extend_from_slice(&reads);
            rows.insert(id, json!({"label":label,"reads":reads,"value":value}));
        }
        Ok(
            json!({"counts":graph.counts().map_err(err)?,"state":hex(graph.state()),"pin":revision,"root":PLAN,"nodes":rows}),
        )
    }
    /// Only address existing selected decisions, and never move a stale branch tip.
    pub fn revise(
        &mut self,
        id: Id,
        value: Decision,
        limits: &Limits,
        stop: &dyn Fn() -> bool,
    ) -> Result<Report> {
        check(stop)?;
        if self.n > limits.max_stories || self.tokens > limits.max_tokens {
            return Err("budget exceeded".into());
        }
        let (mut repository, store, tip) = repo(&self.path)?;
        if tip != self.revision {
            return Err("stale revision".into());
        }
        let g = Graph::open(&store, tip).map_err(err)?;
        let mut mutable = Vec::new();
        for x in dependencies(&g, PLAN)? {
            let roles = dependencies(&g, x)?;
            if roles.len() == 6 {
                mutable.extend_from_slice(&roles[1..5]);
            } else {
                let branch = dependencies(&g, roles[4])?;
                mutable.push(branch[0]);
                mutable.extend(dependencies(&g, branch[1])?)
            }
        }
        if !mutable.contains(&id) {
            return Err("unsupported intervention".into());
        }
        let label = g.get(id).map_err(err)?.record.label;
        let v = match (label, value) {
            (
                "AllocationAccepted" | "Qualified" | "Promoted" | "Standing" | "Local" | "Pooling",
                Decision::Flag(v),
            ) => vec![v as u8],
            ("Interpolation", Decision::Scalar(v)) if learner::weight_allowed(v) => {
                v.to_le_bytes().to_vec()
            }
            ("Background", Decision::Scalar(v)) if [0., 0.5, 1.].contains(&v) => {
                v.to_le_bytes().to_vec()
            }
            _ => return Err("invalid intervention".into()),
        };
        if v == body(&g, id, label)? {
            return Err("unchanged authority".into());
        }
        let mut edits = vec![];
        put(&mut edits, id, label, &v, &dependencies(&g, id)?)?;
        let c = commit(&store, &[tip], &edits).map_err(err)?;
        check(stop)?;
        let new = repository.publish(BRANCH, &c, &[]).map_err(err)?;
        drop(repository);
        *self = Self::open(&self.path, Some(&hex(new)), limits)?;
        Ok(self.info())
    }
}
