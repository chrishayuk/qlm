//! Observe an accepted step before its graph region expires. Evidence uses the
//! operator's own kernels, checked against the output row in that region.
use super::*;
use crate::compose::steps::{PlacedStep, StepOperator};
use qlm_wgraph::Graph;

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionRecord {
    pub family: Family,
    pub step: String,
    pub policy_id: String,
    pub terms: Value,
}

pub(super) fn observe(
    g: &Graph,
    position: NodeId,
    step: &PlacedStep,
    input: &[f64],
    output: &[f64],
    records: &mut Vec<DecisionRecord>,
) -> Result<(), String> {
    let mut add = |family, terms| {
        records.push(DecisionRecord {
            family,
            step: step.name.clone(),
            policy_id: step.op.operator().content().to_string(),
            terms,
        })
    };
    let check = |r: Vec<f64>| {
        if r.len() != output.len()
            || r.iter()
                .zip(output)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("evidence differs from step {}", step.name));
        }
        Ok(())
    };
    match &step.op {
        StepOperator::Numeric(n) => {
            check(n.mix_recorded(g, input, |which, s, p| {
                let f = match which {
                    crate::quantity::ReadStage::Value => Family::Value,
                    crate::quantity::ReadStage::Boolean => Family::Boolean,
                    crate::quantity::ReadStage::AfterAnswer => Family::AfterAnswer,
                    crate::quantity::ReadStage::InWord => Family::InWord,
                };
                add(f, s.evidence(p));
            })?)?;
        }
        StepOperator::CopyRead(c) => {
            use crate::copy_read::compute;
            if let Some(r) = c.reading(g, position)? {
                check(compute::mix(c.params(), Some(&r), input)?)?;
                let proposal = compute::proposal(&r).map_err(|e| e.to_string())?;
                let selection = compute::selection(c.params()).evidence(&proposal);
                let nodes = g.token_nodes();
                let places: Vec<_> = r
                    .places
                    .iter()
                    .zip(&r.weights)
                    .map(|(&i, &w)| json!({"node":nodes[i],"successor":nodes[i+1],"weight":w}))
                    .collect();
                add(
                    Family::Copy,
                    json!({"places":places,"selection":selection,"features":r.features}),
                );
            }
        }
        StepOperator::Slots(s) => {
            check(s.read_recorded(g,input,|kind,p|add(Family::Slot,json!({"kind":kind,"selection":crate::slots::ReadTables::SELECTION.evidence(p)})))?)?;
        }
        StepOperator::ExactMix(x) => {
            let history = x.context(g)?;
            let mut hits = vec![];
            let dist = x
                .memory()
                .dist_recorded(&history, |order, word, count, back| {
                    hits.push((order, word, count, back))
                })?;
            let p = x.params();
            let mut weighted = Vec::new();
            check(crate::mix::log_linear_recorded(
                input,
                &dist,
                p.k_base,
                p.w,
                p.floor,
                |base, memory| weighted.push((base, memory)),
            )?)?;
            add(
                Family::Exact,
                json!({"weighted":weighted,"context":history,"hits":hits,"memory":dist,"k_base":p.k_base,"weight":p.w,"floor":p.floor}),
            );
        }
        StepOperator::EvidenceRead(r) => {
            use crate::evidence_read::{compute::evidence_recorded, history, mix, state};
            let p = r.params();
            let h = history(g, p.end)?;
            let st = state(p, g, position)?;
            let mut terms = vec![];
            let mut topic = vec![];
            let mut sum = p.bias.clone();
            let scores = evidence_recorded(
                p,
                &h,
                &st,
                |i, kind, value| {
                    sum[h.uses[i].word as usize] += value;
                    terms.push(json!({"node":g.token_nodes()[i],"word":h.uses[i].word,"kind":kind,"value":value}));
                },
                |x| topic.push(x),
            )?;
            for (v, x) in sum.iter_mut().zip(&topic) {
                *v += x;
            }
            if let Some(col) = sum
                .iter()
                .zip(&scores)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(format!("evidence terms differ in column {col}"));
            }
            check(mix(p, input, scores.clone())?)?;
            add(
                Family::Evidence,
                json!({"uses":terms,"topic":topic,"bias":p.bias,"scores":scores}),
            );
        }
        _ => {}
    }
    Ok(())
}
