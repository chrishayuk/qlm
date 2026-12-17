//! Acquire → compose → verify (functional) → promote → reuse (R12): the cycle composes triangular from multiply, add
//! and quotient in three invoke steps; `qlm_synth::compose::from_template` promotes that template into one acquired
//! capability; a later cycle with the extended library reaches triangular in ONE invoke step. Capabilities:
//! MID-CURRICULUM-001's frozen library (its own acquired `arithmetic.triangular` is NOT offered). Goal tests that
//! compare values are ORACLES: evaluation controls of these tests, never inference.

mod cycle_support;

use cycle_support::*;
use qlm_alu::Value;
use qlm_block::cycle::*;
use qlm_block::invoke::{BindTable, Bindings, Invocable};
use qlm_block::Domain;
use qlm_program::capability::Library;
use qlm_synth::budget::Meter;
use qlm_synth::compose::{from_template, CallBounds, Case, VerifyPlan};
use qlm_synth::import::library_from_export;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::Graph;

type Test<'a> = dyn Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict + 'a;

/// An oracle (evaluation control): accept a Result holding `want`.
fn oracle(want: i64) -> Box<Test<'static>> {
    Box::new(move |g, t, r, _| {
        if value(g, t, r[0]) == Some(want) {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
    })
}

fn library() -> Library {
    let v: serde_json::Value = serde_json::from_str(include_str!(
        "../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .unwrap();
    library_from_export(&v).unwrap().0
}

/// Runs the invoke kind on input 9 with constants 1 and 2.
fn cycle(
    caps: &[Invocable],
    address: &dyn Fn(&Graph, &Partial) -> Result<Vec<f64>, String>,
    bind: &BindTable,
    max_steps: usize,
) -> CycleOutcome {
    let (mut g, t) = graph();
    let n = quantity(&mut g, &t, 9);
    let consts = [constant(&mut g, &t, 1), constant(&mut g, &t, 2)];
    let alu = alu();
    let inv = InvokeTransform {
        caps,
        binding: qlm_block::cycle::Binding::Counted {
            address,
            bind,
            extra: None,
        },
        alu: &alu,
    };
    let test = oracle(45);
    let cfg = config(max_steps, 4, Bindings::Distinct);
    run_cycle(
        &mut g,
        &t,
        None,
        &[n],
        &consts,
        &[&inv],
        &&*test,
        &cfg,
        None,
    )
    .unwrap()
}

fn counted(arities: &[(usize, usize, usize, &str)]) -> BindTable {
    let mut b = BindTable::new(0.5).unwrap();
    for _ in 0..5 {
        for &(cap, arity, slot, f) in arities {
            b.count(cap, arity, slot, &[f.into()]).unwrap();
        }
    }
    b
}

#[test]
fn a_promoted_template_is_reused_in_one_step() {
    let mut caps = caps(&[
        "arithmetic.multiply",
        "arithmetic.add",
        "arithmetic.quotient",
    ]);
    let bind = counted(&[
        (1, 2, 0, "kind:quantity"),
        (1, 2, 1, "constant:1"),
        (0, 2, 0, "kind:quantity"),
        (0, 2, 1, "kind:result"),
        (2, 2, 0, "kind:result"),
        (2, 2, 1, "constant:2"),
        (3, 1, 0, "kind:quantity"),
    ]);
    // acquire: the cycle composes triangular in three steps
    let address = by_depth(vec![
        vec![-3.0, 0.0, -3.0],
        vec![0.0, -3.0, -3.0],
        vec![-3.0, -3.0, 0.0],
    ]);
    let out = cycle(&caps, &address, &bind, 3);
    assert_eq!(out.status, Status::Reached);
    let chain = &out.chains[0];
    assert_eq!(chain.template.steps.len(), 3);
    // ... and does not reach it in one
    assert_ne!(cycle(&caps, &address, &bind, 1).status, Status::Reached);

    // compose, verify on fresh inputs (the caller's reference: n(n+1)/2), promote
    let mut lib = library();
    let plan = VerifyPlan {
        cases: (10..40)
            .map(|n: i64| Case {
                inputs: vec![Value::int(n)],
                output: Value::int(n * (n + 1) / 2),
            })
            .collect(),
        domain: "integers 10..=39".into(),
    };
    let bounds = CallBounds {
        work: 1 << 16,
        store_bits: 1 << 16,
    };
    let mut meter = Meter::new(u64::MAX, 1 << 30);
    let consts = [Value::int(1), Value::int(2)];
    let p = from_template(
        &chain.template,
        &consts,
        &mut lib,
        &plan,
        &alu(),
        bounds,
        &mut meter,
    )
    .unwrap();
    assert!(p.new);
    assert_eq!(p.provenance.template, chain.template_id);
    let composed_from: Vec<_> = chain.template.steps.iter().map(|s| s.op).collect();
    assert_eq!(p.provenance.composed_from, composed_from);

    // reuse: the extended library reaches triangular in ONE invoke step
    caps.push(Invocable {
        id: p.id,
        name: "composed.triangular".into(),
        op: lib.get(p.id).unwrap(),
        domain: Domain::NonNegativeIntegers,
        work: 1 << 16,
        store_bits: 1 << 16,
        contract: None,
    });
    let address = by_depth(vec![vec![-3.0, -3.0, -3.0, 0.0]]);
    let out = cycle(&caps, &address, &bind, 1);
    assert_eq!(out.status, Status::Reached);
    let best = &out.chains[0];
    assert_eq!(best.verdict, Verdict::Accept);
    assert_eq!(
        best.template.steps,
        [TemplateStep {
            kind: Kind::Invoke,
            op: p.id,
            operands: vec![Ref::Input(0)],
        }]
    );
}
