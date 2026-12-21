mod cycle_support;
use cycle_support::*;
use qlm_alu::Value;
use qlm_block::cycle::*;
use qlm_block::invoke::{BindTable, Bindings};
use qlm_wgraph::NodeKind;

#[test]
fn saved_proposals_cannot_consume_expired_support() {
    let caps = caps(&["arithmetic.add"]);
    let alu = alu();
    let score = uniform(1);
    let bind = BindTable::new(0.5).unwrap();
    let bounds = config(2, 4, Bindings::Distinct).step;
    for binding in [
        Binding::Exhaustive {
            bound: None,
            scorer: &score,
        },
        Binding::Counted {
            address: &score,
            bind: &bind,
            extra: None,
        },
    ] {
        let transform = InvokeTransform {
            caps: &caps,
            binding,
            alu: &alu,
        };
        let (mut g, t) = graph();
        let source = g.add_node(NodeKind::Result, observed()).unwrap();
        let r = g.add_node(NodeKind::Result, observed()).unwrap();
        g.set_attr(r, t.quantity.value, Value::int(5)).unwrap();
        g.add_edge(r, t.quantity.derived_from, source, 1.0).unwrap();
        let other = quantity(&mut g, &t, 4);
        let at = Partial {
            inputs: vec![r, other],
            initial: vec![None; 2],
            constants: vec![],
            steps: vec![],
            log_score: 0.0,
        };
        let propose = |g: &qlm_wgraph::Graph| transform.propose(g, &t, &at, &bounds, 10000);
        let saved = propose(&g).unwrap().proposals.remove(0);
        let expired = g.types.id(selection::names::EXPIRED);
        g.set_attr(source, expired, Value::Bool(true)).unwrap();
        let before = fingerprint(&g);
        let err = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap_err();
        assert_eq!(err.work, 0);
        assert!(propose(&g).is_err());
        assert_eq!(fingerprint(&g), before);
        g.set_attr(source, expired, Value::Bool(false)).unwrap();
        let applied = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap();
        assert_eq!(value(&g, &t, applied.results[0]), Some(9));
    }
}

#[test]
fn scoring_requires_live_step_outputs_and_reports_dependency_cycles() {
    use qlm_block::capability_address::{fit_capability_address, CapabilityRecord};
    let caps = caps(&["arithmetic.add"]);
    let op = caps[0].id;
    let table = fit_capability_address(
        &[CapabilityRecord {
            capability: op,
            features: vec!["state:results=1".into()],
        }],
        0.5,
        &["state".into()],
    )
    .unwrap();
    let (mut g, t) = graph();
    let r = g.add_node(NodeKind::Result, observed()).unwrap();
    g.set_attr(r, t.quantity.value, Value::int(5)).unwrap();
    let mut at = Partial {
        inputs: vec![quantity(&mut g, &t, 2), quantity(&mut g, &t, 3)],
        constants: vec![],
        initial: vec![None; 2],
        steps: vec![],
        log_score: 0.0,
    };
    let independent = at.clone();
    at.steps.push(StepRecord {
        step: TemplateStep {
            kind: Kind::Invoke,
            op,
            operands: vec![Ref::Input(0), Ref::Input(1)],
        },
        results: vec![r],
        raw: 0.0,
        combined: 0.0,
        content: op,
        event: None,
        stop_log_prob: None,
    });
    let score = |g: &qlm_wgraph::Graph, partial: &Partial| {
        table.score_partial(g, &t.quantity, None, partial, &caps)
    };
    let baseline = score(&g, &independent).unwrap();
    let live = score(&g, &at).unwrap();
    let rejected = g.types.id(REJECTED);
    g.set_attr(r, rejected, Value::Bool(true)).unwrap();
    assert_eq!(
        score(&g, &at),
        Err(ScorerError::IneligibleResult { node: r })
    );
    g.set_attr(r, rejected, Value::Bool(false)).unwrap();
    assert_eq!(score(&g, &at).unwrap(), live);
    g.add_edge(r, t.quantity.derived_from, r, 1.0).unwrap();
    assert_eq!(
        score(&g, &at),
        Err(ScorerError::Eligibility(
            selection::EligibilityError::Cycle { node: r }
        ))
    );
    assert_eq!(score(&g, &independent).unwrap(), baseline);
}
