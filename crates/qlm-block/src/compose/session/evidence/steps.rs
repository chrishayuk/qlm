//! Observe an accepted step before its graph region expires. Evidence uses the
//! operator's own kernels, checked against the output row in that region.
use super::*;
use crate::compose::steps::{PlacedStep, StepOperator};
use crate::state::Graph;

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionRecord {
    pub family: Family,
    /// Zero-based placement in the composition order, including inactive steps.
    pub index: usize,
    pub step: String,
    pub substage: Option<String>,
    pub policy_id: String,
    pub terms: Value,
}

pub(super) fn observe(
    g: &Graph,
    position: NodeId,
    (index, step, inspection): (usize, &PlacedStep, &crate::cycle::Traversal<'_>),
    input: &[f64],
    output: &[f64],
    records: &mut Vec<DecisionRecord>,
    mismatch: &mut Option<EvidenceRefusal>,
) -> Result<(), String> {
    let mut add = |family, terms, substage: Option<&str>| {
        records.push(DecisionRecord {
            family,
            index,
            step: step.name.clone(),
            substage: substage.map(str::to_owned),
            policy_id: step.op.operator().content().to_string(),
            terms,
        })
    };
    let mut fail = |family, column| {
        *mismatch = Some(EvidenceRefusal::StepSum { family, column });
        format!("evidence differs from step {}", step.name)
    };
    let mut check = |family, r: Vec<f64>| {
        if let Some(col) = r
            .iter()
            .zip(output)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(fail(family, col));
        }
        if r.len() != output.len() {
            return Err(fail(family, r.len().min(output.len())));
        }
        Ok(())
    };
    match &step.op {
        StepOperator::Numeric(n) => {
            check(
                Family::Numeric,
                n.mix_recorded(g, input, |which, _, _| {
                    let f = match which {
                        crate::quantity::ReadStage::Value => Family::Value,
                        crate::quantity::ReadStage::Boolean => Family::Boolean,
                        crate::quantity::ReadStage::AfterAnswer => Family::AfterAnswer,
                        crate::quantity::ReadStage::InWord => Family::InWord,
                    };
                    add(f, Value::Null, None);
                })?,
            )?;
        }
        StepOperator::CopyRead(c) => {
            use crate::copy_read::compute;
            if let Some(r) = c.reading(g, position)? {
                let proposal = compute::proposal(&r).map_err(|e| e.to_string())?;
                let sel = compute::selection(c.params());
                let mut actual = Vec::new();
                check(
                    Family::Copy,
                    sel.apply_recorded(input, Some(&proposal), |&term| actual.push(term))
                        .map_err(|e| e.to_string())?,
                )?;
                let selection = sel.evidence(&proposal, &actual);
                if let Err(col) = check_additions(&selection, &actual) {
                    return Err(fail(Family::Copy, col));
                }
                let nodes = g
                    .token_sequence()
                    .map_err(|e| format!("copy sequence: {e:?}"))?;
                let places: Vec<_> = r
                    .places
                    .iter()
                    .zip(&r.weights)
                    .map(|(&i, &w)| json!({"node":nodes[i],"successor":nodes[i+1],"weight":w}))
                    .collect();
                let unresolved: Vec<_> = r.unresolved.iter().map(|&i| nodes[i]).collect();
                add(
                    Family::Copy,
                    json!({"places":places,"selection":selection,"features":r.features,"unresolved":unresolved,
                        "fitted_under":c.params().fitted_under,"runs_under":crate::copy_read::COPY_READ_SEMANTICS}),
                    None,
                );
            }
        }
        StepOperator::Slots(s) => {
            check(
                Family::Slot,
                s.read_recorded(g, input, |stage, _| {
                    add(Family::Slot, Value::Null, Some(stage))
                })?,
            )?;
        }
        StepOperator::ExactMix(x) => {
            let mut hits = vec![];
            let read = x.read_recorded(g, position, |order, word, count, back| {
                hits.push((order, word, count, back))
            })?;
            let mut weighted = Vec::new();
            let row = x.mix_recorded(input, &read, |base, memory| weighted.push((base, memory)))?;
            check(Family::Exact, row)?;
            let p = x.params();
            add(
                Family::Exact,
                json!({"weighted":weighted,"nodes":read.nodes,"context":read.context,"hits":hits,"memory":read.memory,"k_base":p.k_base,"weight":p.w,"floor":p.floor}),
                None,
            );
        }
        StepOperator::EvidenceRead(r) => {
            use crate::evidence_read::{compute::evidence_recorded, history, mix, state};
            let p = r.params();
            let nodes = g
                .token_sequence()
                .map_err(|e| format!("evidence sequence: {e:?}"))?;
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
                    terms.push(
                        json!({"node":nodes[i],"word":h.uses[i].word,"kind":kind,"value":value}),
                    );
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
                return Err(fail(Family::Evidence, col));
            }
            check(Family::Evidence, mix(p, input, scores.clone())?)?;
            add(
                Family::Evidence,
                json!({"uses":terms,"topic":topic,"bias":p.bias,"scores":scores}),
                None,
            );
        }
        // Exhaustive by design. Every new operator must declare coverage.
        StepOperator::MaskEvidence(_) => add(Family::MaskEvidence, Value::Null, None),
        StepOperator::Spell(_) => add(Family::Spell, Value::Null, None),
        StepOperator::Occurrences(read) => {
            let mut visit = inspection.visitor(step.op.operator().physical(g));
            let (row, terms) = read.evidence(g, input, &mut visit)?;
            check(Family::Other, row)?;
            add(Family::Other, terms, Some(crate::occurrence::NAME));
        }
        StepOperator::Clauses(read) => {
            let (row, terms) = read.evidence(g, input)?;
            check(Family::Other, row)?;
            add(Family::Other, terms, Some(crate::clause_read::NAME));
        }
        StepOperator::Selected(read) => {
            let mut evidence = Value::Null;
            let row = read
                .predict_observed(g, input, |found, strength| {
                    let words: Vec<Value> = found
                        .iter()
                        .map(|(w, s)| json!({"word":w,"weight":s}))
                        .collect();
                    let status = match (found.is_empty(), strength) {
                        (true, _) => "no_eligible_word",
                        (false, None) => "redistributed",
                        (false, Some(0.)) => "contribution_suppressed",
                        (false, Some(_)) => "contributed",
                    };
                    evidence =
                        json!({"form":crate::selected_read::NAME,"words":words,"status":status});
                    if let Some(v) = strength {
                        evidence["strength"] = json!(v);
                    }
                })
                .map_err(|e| e.to_string())?;
            check(Family::Other, row)?;
            add(Family::Other, evidence, Some(crate::selected_read::NAME));
        }
        StepOperator::Invocation(invocation) => {
            let (row, terms) = invocation.explain(g, input, inspection)?;
            check(Family::Other, row)?;
            add(Family::Other, terms, Some("graph_call"));
        }
        StepOperator::Other(_) => add(Family::Other, Value::Null, None),
    }
    Ok(())
}

// Verify the exported sequence itself, including repeated outcomes and order.
fn check_additions(report: &Value, actual: &[(usize, f64)]) -> Result<(), usize> {
    let terms = report["additions"].as_array().ok_or(0usize)?;
    for (i, &(column, x)) in actual.iter().enumerate() {
        let term = terms.get(i).ok_or(column)?;
        if term[0].as_u64() != Some(column as u64)
            || term[1].as_f64().map(f64::to_bits) != Some(x.to_bits())
        {
            return Err(column);
        }
    }
    if let Some(extra) = terms.get(actual.len()) {
        return Err(extra[0].as_u64().unwrap_or_default() as usize);
    }
    Ok(())
}

#[test]
fn perturbed_export_is_refused_even_when_the_step_output_was_correct() {
    use crate::cycle::{selection::Empty, Opens, ReadProposal, Scale, Selection};
    let selection = Selection {
        opens: Opens::Always,
        floor: crate::mix::Floor::None,
        empty: Empty::Skip,
    };
    let proposal = ReadProposal::new(0.5, vec![(1, 0.25), (1, 0.75)], Scale::Gate).unwrap();
    let mut terms = vec![];
    let row = selection
        .apply_recorded(&[0., f64::NEG_INFINITY], Some(&proposal), |&term| {
            terms.push(term)
        })
        .unwrap();
    assert_eq!(row, vec![0.5_f64.ln(); 2]);
    let mut report = selection.evidence(&proposal, &terms);
    assert_eq!(check_additions(&report, &terms), Ok(()));
    report["additions"][1][1] = json!(0.125);
    assert_eq!(check_additions(&report, &terms), Err(1));
    report["additions"] = json!([[1, 0.125]]);
    assert_eq!(check_additions(&report, &terms), Err(1));
}
