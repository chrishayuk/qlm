//! The cycle inside one outer region: only the kept chains are committed.

use super::driver::run_cycle;
use super::types::*;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;
use std::sync::atomic::AtomicBool;

fn err(e: qlm_wgraph::StateError) -> String {
    format!("{e:?}")
}

/// [`run_cycle`] inside one outer region (`scope.region`): when the cycle ends, only the best `scope.keep`
/// ACCEPTED chains are committed (every step's Results, Event nodes and state versions, and what they were derived
/// from inside the region); everything else the cycle wrote is released: continued derivations, sibling state
/// versions, rejected evidence. So an entity two derivations changed has one current state afterwards, and a
/// cycle that ends without an accept leaves the graph as it was.
///
/// The outcome reports only the kept chains, under their committed ids; rejections keep their records with
/// `results: None`. If the enclosing scope refuses the commit, nothing is kept and the status is `Full`. On an
/// error the outer region is discarded (the graph is as before the call).
#[allow(clippy::too_many_arguments)]
pub fn run_cycle_scoped(
    g: &mut Graph,
    t: &CycleTypes,
    goal: Option<NodeId>,
    inputs: &[NodeId],
    constants: &[NodeId],
    transforms: &[&dyn Transform],
    test: &dyn GoalTest,
    cfg: &CycleConfig,
    cancel: Option<&AtomicBool>,
    scope: Scope,
) -> Result<CycleOutcome, String> {
    let outer = g.open_region(scope.region).map_err(err)?;
    let mut out = match run_cycle(g, t, goal, inputs, constants, transforms, test, cfg, cancel) {
        Ok(out) => out,
        Err(e) => {
            g.discard_region(&outer).map_err(err)?;
            return Err(e);
        }
    };
    let accepted: Vec<Chain> = (out.chains.drain(..))
        .filter(|c| c.verdict == Verdict::Accept)
        .collect();
    let released = accepted.len().saturating_sub(scope.keep);
    if released > 0 {
        out.completeness.add(CutBy::Keep { released });
    }
    let kept: Vec<Chain> = accepted.into_iter().take(scope.keep).collect();
    let roots: Vec<NodeId> = (kept.iter())
        .flat_map(|c| c.results.iter().flatten().chain(c.events.iter().flatten()))
        .copied()
        .collect();
    for r in &mut out.rejected {
        r.results = None;
    }
    match g.commit_region(&outer, &roots) {
        Ok(remap) => {
            let id = |n: NodeId| remap.get(n).expect("a kept chain's node is kept");
            out.chains = (kept.into_iter())
                .map(|mut c| {
                    for r in c.results.iter_mut().flatten() {
                        *r = id(*r);
                    }
                    for e in c.events.iter_mut().flatten() {
                        *e = id(*e);
                    }
                    c
                })
                .collect();
        }
        Err(_) => {
            g.discard_region(&outer).map_err(err)?;
            out.status = Status::Full;
            out.completeness.add(CutBy::Full);
        }
    }
    Ok(out)
}
