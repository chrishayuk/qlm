//! Experimental scheduling over existing native actions and blocks.
use super::*;
use qlm_block::capability_address::{
    all_families, fit_capability_address, CapabilityAddress, CapabilityRecord,
};
use qlm_program::{
    capability::{self, Id},
    graph::{Action, Control, GraphNode, Next, ProgramGraph},
};
use qlm_synth::{exact, library::Block};

fn key(t: &Task, a: &Action) -> R<Id> {
    let regs: Vec<_> = (0..t.frame.data).map(Reg).collect();
    let op = Operation {
        data: t.frame.data,
        constants: constants(t),
        inputs: regs.clone(),
        outputs: regs,
        memory: Memory::ReadOnly,
        steps: StepBound {
            base: 2,
            max: 2,
            per_unit: 0,
        },
        graph: ProgramGraph {
            nodes: vec![GraphNode {
                action: a.clone(),
                control: Control::Always(Some(Next::Halt)),
            }],
            operations: vec![],
        },
    };
    Ok(capability::id(&op).map_err(|e| format!("{e:?}"))?)
}
pub(super) fn aligned(b: &Block) -> bool {
    b.binding.iter().copied().eq(0..b.binding.len())
}
pub(super) fn fit(t: &Task, history: &str, space: &mut Space) -> R<Value> {
    let old = bank(&[history.into()], t)?;
    let offers = Space::with_library(t, &old).map_err(|e| format!("{e:?}"))?;
    let first = &offers
        .blocks
        .iter()
        .find(|b| aligned(b))
        .ok_or("no matching interface")?
        .graph
        .nodes[0]
        .action;
    let record = CapabilityRecord {
        features: vec![],
        capability: key(t, first)?,
    };
    let table = fit_capability_address(&[record], 1., &all_families())?;
    let model = table.to_json();
    let restored = CapabilityAddress::from_json(&model)?;
    if restored != table {
        return Err("policy roundtrip".into());
    }
    let ids = space
        .actions
        .iter()
        .map(|a| key(t, a))
        .collect::<R<Vec<_>>>()?;
    if !ids.contains(&key(t, first)?) {
        return Err("historical action outside vocabulary".into());
    }
    let scores = restored.log_scores(&[], &ids);
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    space.actions = order.iter().map(|&i| space.actions[i].clone()).collect();
    Ok(
        json!({"checkpoint":Checkpoint::open(history)?.id,"table_json":model.to_string(),"first":format!("{first:?}"),"score_bits":scores.iter().map(|s|s.to_bits()).collect::<Vec<_>>(),"ids":ids.iter().map(|x|x.to_string()).collect::<Vec<_>>()}),
    )
}
pub(super) fn compose(b: &Block, a: Option<&Action>) -> ProgramGraph {
    if let Some(a) = a {
        let mut nodes = vec![GraphNode {
            action: a.clone(),
            control: Control::Always(Some(Next::Node(1))),
        }];
        nodes.extend(qlm_program::compose::relabel(
            &b.graph,
            &|r| r,
            1,
            Some(Next::Halt),
        ));
        ProgramGraph {
            nodes,
            operations: vec![],
        }
    } else {
        b.graph.clone()
    }
}
pub(super) fn score(t: &Task, g: &ProgramGraph, x: &[Example], meter: &mut Meter) -> R<usize> {
    meter.expand().map_err(|e| format!("probe budget: {e:?}"))?;
    let mut hits = 0;
    for ex in x {
        hits += usize::from(
            exact::reproduces(t, g, ex, Limits::bounded(4096, 8192), &mut meter.work)
                .map_err(|_| "probe work")?,
        );
    }
    Ok(hits)
}
pub(super) fn shuffle<T>(v: &mut [T], s: &mut u64) {
    for i in (1..v.len()).rev() {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        v.swap(i, (*s as usize) % (i + 1));
    }
}
pub(super) fn prepare(
    spec: &str,
    t: &Task,
    x: &[Example],
    space: &mut Space,
    meter: &mut Meter,
) -> R<(Value, Option<ProgramGraph>)> {
    let p = spec.splitn(3, ',').collect::<Vec<_>>();
    let [mode, seed, history] = p.as_slice() else {
        return Err("schedule requires mode,seed,history|-".into());
    };
    let mut s = seed.parse::<u64>()?;
    if s == 0 || space.blocks.is_empty() {
        return Err("positive seed and imports required".into());
    }
    let mut policy = Value::Null;
    if *history != "-" {
        policy = fit(t, history, space)?;
    }
    let mut report = json!({"mode":mode,"seed":seed,"policy":policy,"actions":space.actions.len(),"offers":space.blocks.len()});
    let mut solved = None;
    match *mode {
        "order" => {}
        "align" => space.blocks.retain(aligned),
        "random" => shuffle(&mut space.actions, &mut s),
        "random-align" => {
            shuffle(&mut space.actions, &mut s);
            space.blocks.retain(aligned)
        }
        "direct" | "look" | "look-align" | "accept" | "accept-all" => {
            let a = if *mode == "direct" {
                None
            } else {
                space.actions.first()
            };
            let mut ranks = vec![];
            let mut best = None;
            for b in space
                .blocks
                .iter()
                .filter(|b| aligned(b) || *mode == "accept-all")
            {
                let g = compose(b, a);
                let hits = score(t, &g, x, meter)?;
                ranks.push(json!([b.entry, b.binding, hits]));
                if best.is_none_or(|(_, v)| v < hits) {
                    best = Some((b.entry, hits));
                }
                if hits == x.len() && solved.is_none() && mode.starts_with("accept") {
                    solved = Some(g)
                }
            }
            let winner = best.ok_or("no aligned blocks")?.0;
            report["scores"] = json!(ranks);
            report["selected"] = json!(winner);
            if !mode.starts_with("accept") {
                space
                    .blocks
                    .retain(|b| b.entry == winner && (*mode != "look-align" || aligned(b)));
            }
        }
        _ => return Err("unknown mode".into()),
    }
    report["probe_expansions"] = json!(meter.expansions);
    report["probe_steps"] = json!(meter.work.used);
    report["first"] = json!(format!("{:?}", space.actions[0]));
    Ok((report, solved))
}

/// A compatibility heuristic. Never collapse graph or occurrence identities by this score.
pub(super) fn rank(t: &Task, history: &str, space: &mut Space) -> R<Value> {
    let old = bank(&[history.into()], t)?;
    let offers = Space::with_library(t, &old).map_err(|e| format!("{e:?}"))?;
    let nodes = &offers
        .blocks
        .iter()
        .find(|b| aligned(b))
        .ok_or("history layout")?
        .graph
        .nodes;
    let records = nodes
        .iter()
        .map(|n| {
            Ok(CapabilityRecord {
                features: vec![],
                capability: key(t, &n.action)?,
            })
        })
        .collect::<R<Vec<_>>>()?;
    let table = fit_capability_address(&records, 1., &all_families())?;
    let ids = space
        .actions
        .iter()
        .map(|a| key(t, a))
        .collect::<R<Vec<_>>>()?;
    let weights = table.log_scores(&[], &ids);
    let mut scores = vec![0.; space.blocks.len()];
    for b in &space.blocks {
        let mut sum = 0.;
        for node in &b.graph.nodes {
            let i = space
                .actions
                .iter()
                .position(|a| a == &node.action)
                .ok_or("action outside vocabulary")?;
            sum += weights[i];
        }
        scores[b.entry] = sum / b.graph.nodes.len() as f64;
    }
    space
        .blocks
        .sort_by(|a, b| scores[b.entry].total_cmp(&scores[a.entry]));
    Ok(table.to_json())
}
