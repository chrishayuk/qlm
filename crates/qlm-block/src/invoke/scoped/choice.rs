//! The two terminal demands may overlap. Propagate both backwards in
//! dependency order, marking the predicate and its ancestors unconditional.
use super::*;
use qlm_program::template::{Ref, Template};

pub(super) const FEATURE: &str = "research-conditional-graph/3";
pub(super) const CONDITION: &str = "scope.condition";

#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Select {
    pub test: usize,
    pub otherwise: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Choice {
    pub test: usize,
    pub yes: usize,
    pub no: usize,
}

impl Choice {
    pub fn demands(self, t: &Template) -> Result<Vec<Option<bool>>, String> {
        if self.yes == self.no || self.test < 2 || self.yes == 0 || self.no == 0 {
            return Err("invalid conditional roots".into());
        }
        let mut demand = vec![0u8; t.steps.len()];
        demand[self.test] = 3;
        demand[self.yes] |= 1;
        demand[self.no] |= 2;
        for i in (0..t.steps.len()).rev() {
            let d = demand[i];
            if d == 0 {
                return Err("orphaned declaration".into());
            }
            for p in t.steps[i].operands.iter().filter_map(Ref::step) {
                demand[p] |= d;
            }
        }
        Ok(demand
            .into_iter()
            .map(|d| match d {
                1 => Some(true),
                2 => Some(false),
                _ => None,
            })
            .collect())
    }
    pub fn hash(self, h: &mut ContentHasher) {
        h.text(FEATURE);
        for i in [self.test, self.yes, self.no] {
            h.n(i as u64);
        }
    }
}

pub(super) fn relation(i: usize) -> String {
    format!("scope.result.{i}")
}

fn truth(g: &Graph, n: usize) -> Result<bool, String> {
    let value = get(g, n, VALUE).ok_or("predicate missing")?;
    if value == &Value::int(1) {
        Ok(true)
    } else if value == &Value::int(0) {
        Ok(false)
    } else {
        Err("not an indicator".into())
    }
}

impl Choice {
    /// No historical predicate can request current work. Before the test has
    /// been produced the projection is dormant, including after unrelated edits.
    pub fn guard(
        self,
        g: &Graph,
        q: usize,
        delta: &AppliedWrites,
        v: &mut Visit<'_>,
        desired: bool,
        (consumer, checks): (&Bound, &mut selection::Eligibility<'_>),
    ) -> Result<Option<usize>, String> {
        let name = relation(self.test);
        charge(v, delta.edges.len() as u64, 4 + checks.held())?;
        let mut candidates = delta.edges.iter().filter(|(_, k, _, _)| *k == name);
        let trigger = candidates.next();
        charge(v, 4, 4 + checks.held())?;
        let (at, n) = match trigger {
            Some(&(at, _, n, _)) => (at, n),
            None => match last(g, q, &name) {
                Some(n) => (q, n),
                None if consumer.waits_for_guard(g, q, &mut |r, h| v(r, h + checks.held()))? => {
                    return Ok(None)
                }
                None => return Err("no retained predicate".into()),
            },
        };
        if at != q
            || candidates.next().is_some()
            || last(g, q, &name) != Some(n)
            || g.kind(n) != Some(NodeKind::Result)
        {
            return Err("invalid guard".into());
        }
        if checks
            .inspect(n, v)
            .map_err(|e| format!("{e:?}"))?
            .is_some()
        {
            if trigger.is_none()
                && consumer.waits_for_guard(g, q, &mut |r, h| v(r, h + checks.held()))?
            {
                return Ok(None);
            }
            return Err("stale predicate".into());
        }
        Ok((truth(g, n)? == desired).then_some(n))
    }

    pub fn selected(
        self,
        g: &Graph,
        q: usize,
        v: &mut Visit<'_>,
        checks: &mut selection::Eligibility<'_>,
    ) -> Result<Option<usize>, String> {
        charge(v, 3, 3 + checks.held())?;
        let Some(n) = last(g, q, &relation(self.test)) else {
            return Ok(None);
        };
        if checks
            .inspect(n, v)
            .map_err(|e| format!("{e:?}"))?
            .is_some()
        {
            return Err("stale predicate".into());
        }
        let active = if truth(g, n)? { self.yes } else { self.no };
        Ok(Some(
            last(g, q, &relation(active)).ok_or("unresolved active output")?,
        ))
    }
}
