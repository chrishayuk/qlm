mod cycle_support;
use cycle_support::*;
use qlm_alu::Value;
use qlm_block::cycle::*;
use qlm_block::invoke::{BindTable, Bindings};
use qlm_block::state::{Graph, NodeId, NodeKind};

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
        let propose = |g: &qlm_block::state::Graph| transform.propose(g, &t, &at, &bounds, 10000);
        let saved = propose(&g).unwrap().proposals.remove(0);
        let expired = g.types.id(selection::names::EXPIRED);
        g.set_attr(source, expired, Value::Bool(true)).unwrap();
        let before = fingerprint(&g);
        let err = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap_err();
        assert_eq!(err.work, 0);
        assert_eq!(
            err.reason,
            RefusalReason::Undecided(Undecided::IneligibleResult { node: r })
        );
        assert!(
            matches!(propose(&g), Err(TransformError::Scorer(ScorerError::IneligibleResult {node})) if node==r)
        );
        assert_eq!(fingerprint(&g), before);
        g.set_attr(source, expired, Value::Bool(false)).unwrap();
        let applied = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap();
        assert_eq!(value(&g, &t, applied.results[0]), Some(9));
        g.add_edge(r, t.quantity.derived_from, r, 1.0).unwrap();
        let before = fingerprint(&g);
        let err = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap_err();
        assert_eq!(
            err.reason,
            RefusalReason::Undecided(Undecided::Eligibility(selection::EligibilityError::Cycle {
                node: r
            }))
        );
        assert_eq!(fingerprint(&g), before);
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
        application: 0,
        offer: None,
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
    let score = |g: &qlm_block::state::Graph, partial: &Partial| {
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

#[test]
fn state_counts_only_valued_live_operands() {
    use qlm_block::invoke::state_features;
    let (mut g, t) = graph();
    quantity(&mut g, &t, 3);
    let baseline = state_features(&g, &t.quantity).unwrap();
    assert_eq!(baseline, ["state:quantities=1", "state:results=0"]);
    let missing = g.add_node(NodeKind::Quantity, observed()).unwrap();
    let rejected = g.types.id(REJECTED);
    let other = quantity(&mut g, &t, 4);
    g.set_attr(other, rejected, Value::Bool(true)).unwrap();
    assert_eq!(state_features(&g, &t.quantity).unwrap(), baseline);
    g.set_attr(missing, t.quantity.value, Value::Bool(true))
        .unwrap();
    assert_eq!(
        state_features(&g, &t.quantity).unwrap(),
        ["state:quantities=2", "state:results=0", "state:bool-values"]
    );
}

#[test]
fn one_expired_branch_does_not_abort_its_live_sibling() {
    use qlm_block::state::{Graph, NodeId};
    struct ExpireFirst<'a>(InvokeTransform<'a>, std::cell::Cell<bool>);
    impl Transform for ExpireFirst<'_> {
        fn kind(&self) -> Kind {
            Kind::Invoke
        }
        fn scorer(&self) -> &dyn Scorer {
            self.0.scorer()
        }
        fn propose(
            &self,
            g: &Graph,
            t: &CycleTypes,
            at: &Partial,
            b: &StepBounds,
            w: u64,
        ) -> Result<Proposed, TransformError> {
            self.0.propose(g, t, at, b, w)
        }
        fn apply(
            &self,
            g: &mut Graph,
            t: &CycleTypes,
            at: &Partial,
            p: &Proposal,
            b: &StepBounds,
            w: u64,
        ) -> Result<Applied, StepRefusal> {
            let applied = self.0.apply(g, t, at, p, b, w)?;
            if !self.1.replace(true) {
                let expired = g.types.id(selection::names::EXPIRED);
                g.set_attr(applied.results[0], expired, Value::Bool(true))
                    .unwrap();
            }
            Ok(applied)
        }
    }
    let (mut g, t) = graph();
    let inputs = [2, 3, 7].map(|v| quantity(&mut g, &t, v));
    let caps = caps(&["arithmetic.add"]);
    let alu = alu();
    let score = uniform(1);
    let tr = ExpireFirst(
        InvokeTransform {
            caps: &caps,
            alu: &alu,
            binding: Binding::Exhaustive {
                bound: None,
                scorer: &score,
            },
        },
        false.into(),
    );
    let goal = |_: &Graph, _: &CycleTypes, _: &[NodeId], at: &Partial| {
        if at.depth() == 2 {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
    };
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &inputs,
        &[],
        &[&tr],
        &goal,
        &config(2, 32, Bindings::Distinct),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    assert!(!out.chains.is_empty());
    assert!(
        matches!(out.completeness,Completeness::Cut(ref cuts) if cuts.contains(&CutBy::Undecided{refused:1}))
    );
}

/// Guardian finding G-1 at e324a565: a proposal saved before a mention was edited names a version that is no longer
/// current. It is refused, typed, before any work and with nothing written, as are proposing from it and scoring
/// it. The version an edit put in its place, and a derivation that never read it, are as they were.
#[test]
fn saved_proposals_cannot_consume_a_superseded_mention() {
    use qlm_block::capability_address::{fit_capability_address, CapabilityRecord};
    use qlm_block::invoke::{invoke_step, InvokeConfig, Operand};
    use qlm_block::slots::{is_current, supersede, NotCurrentCause};
    let caps = caps(&["arithmetic.add"]);
    let alu = alu();
    let score = uniform(1);
    let bind = BindTable::new(0.5).unwrap();
    let bounds = config(2, 4, Bindings::Distinct).step;
    let record = CapabilityRecord {
        capability: caps[0].id,
        features: vec!["state:quantities=2".into()],
    };
    let table = fit_capability_address(&[record], 0.5, &["state".into()]).unwrap();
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
        let [old, other, third] = [3, 4, 5].map(|v| quantity(&mut g, &t, v));
        let over = |a, b| Partial {
            inputs: vec![a, b],
            initial: vec![None; 2],
            constants: vec![],
            steps: vec![],
            log_score: 0.0,
        };
        let (at, independent) = (over(old, other), over(other, third));
        let propose = |g: &qlm_block::state::Graph, at: &Partial| {
            transform.propose(g, &t, at, &bounds, 10000)
        };
        let saved = propose(&g, &at).unwrap().proposals.remove(0);
        let unaffected = propose(&g, &independent).unwrap().proposals;
        let new = quantity(&mut g, &t, 6);
        apply_writes(
            &mut g,
            None,
            &[supersede(Place::Node(old), Place::Node(new))],
        )
        .unwrap();
        assert!(!is_current(&g, old) && is_current(&g, new));
        let cause = NotCurrentCause::Superseded;
        let before = fingerprint(&g);
        let err = transform
            .apply(&mut g, &t, &at, &saved, &bounds, 10000)
            .unwrap_err();
        assert_eq!(err.work, 0);
        assert_eq!(
            err.reason,
            RefusalReason::Undecided(Undecided::NotCurrent { node: old, cause })
        );
        let stale = ScorerError::NotCurrent { node: old, cause };
        assert_eq!(
            propose(&g, &at).err(),
            Some(TransformError::Scorer(stale.clone()))
        );
        assert_eq!(
            table.score_partial(&g, &t.quantity, None, &at, &caps),
            Err(stale.clone())
        );
        // the standalone step refuses an operand its caller kept, too
        let kept = [old, other].map(|node| Operand {
            node,
            feats: vec![],
        });
        let step = InvokeConfig {
            top_caps: 1,
            max_operands: 2,
            max_bindings: 2,
            bindings: Bindings::Distinct,
            require: None,
            write: false,
        };
        let refused = invoke_step(
            &mut g,
            &t.quantity,
            other,
            &caps,
            &[0.0],
            &bind,
            &kept,
            &step,
            &alu,
        )
        .unwrap_err();
        assert!(refused.contains(&stale.to_string()), "{refused}");
        assert_eq!(fingerprint(&g), before);
        assert_eq!(value(&g, &t, old), Some(3), "history stays readable");
        // controls: a derivation that never read it proposes what it did, and the new version is an operand
        assert_eq!(propose(&g, &independent).unwrap().proposals, unaffected);
        let applied = transform
            .apply(&mut g, &t, &over(new, other), &saved, &bounds, 10000)
            .unwrap();
        assert_eq!(value(&g, &t, applied.results[0]), Some(10));
    }
}

/// A problem quantity an edit superseded is one fault of the search's arguments: refused once, before any depth, with
/// nothing written. It was N undecided cuts, one per extension it was offered to.
#[test]
fn a_search_over_a_superseded_input_is_refused_at_its_start() {
    use qlm_block::slots::{supersede, NotCurrentCause};
    let caps = caps(&["arithmetic.add"]);
    let alu = alu();
    let score = uniform(1);
    let transform = InvokeTransform {
        caps: &caps,
        alu: &alu,
        binding: Binding::Exhaustive {
            bound: None,
            scorer: &score,
        },
    };
    let goal = |_: &Graph, _: &CycleTypes, _: &[NodeId], _: &Partial| Verdict::Accept;
    let search = |g: &mut Graph, t: &CycleTypes, inputs: &[NodeId], constants: &[NodeId]| {
        let cfg = config(1, 32, Bindings::Distinct);
        run_cycle(
            g,
            t,
            None,
            inputs,
            constants,
            &[&transform],
            &goal,
            &cfg,
            None,
        )
    };
    let (mut g, t) = graph();
    let [old, other, new] = [3, 4, 6].map(|v| quantity(&mut g, &t, v));
    apply_writes(
        &mut g,
        None,
        &[supersede(Place::Node(old), Place::Node(new))],
    )
    .unwrap();
    let before = fingerprint(&g);
    for (inputs, constants) in [(vec![old, other], vec![]), (vec![other], vec![old])] {
        assert_eq!(
            search(&mut g, &t, &inputs, &constants).unwrap_err(),
            CycleError::Config(ConfigError::NotCurrent {
                node: old,
                cause: NotCurrentCause::Superseded
            })
        );
        assert_eq!(fingerprint(&g), before);
    }
    // the control: its new version is an input like any other
    let out = search(&mut g, &t, &[new, other], &[]).unwrap();
    assert_eq!(out.status, Status::Reached);
}
