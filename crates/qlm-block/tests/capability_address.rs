//! Capability addressing over the working graph's Capability nodes (C1): the candidates are the nodes a library
//! writes (MID-CURRICULUM-001's frozen library, resolved through `ModelLibrary`), the scorer a counted table
//! P(capability | state features) fitted from the cycle's own Accepted chains on training inputs.
//!
//! Goal tests that compare a value with the program's answer are ORACLES: they produce the training derivations and
//! the evaluation's "needed capability", never inference. The fitted scorer itself reads only the graph.

mod cycle_support;

use cycle_support::*;
use qlm_block::capability_address::*;
use qlm_block::cycle::*;
use qlm_block::invoke::{invoke_step, operands, BindTable, Bindings, Invocable, InvokeConfig};
use qlm_block::reads::Address;
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, NodeKind};
use qlm_block::{Domain, ModelLibrary};
use qlm_synth::import::library_from_export;

fn model_library() -> ModelLibrary {
    let v: serde_json::Value = serde_json::from_str(include_str!(
        "../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .unwrap();
    ModelLibrary::new(library_from_export(&v).unwrap().0).unwrap()
}

/// The names of the library's capabilities, by id (for reports only: the engine never reads names).
fn names() -> Vec<(qlm_program::capability::Id, String)> {
    let v: serde_json::Value = serde_json::from_str(include_str!(
        "../../qlm-synth/tests/fixtures/curriculum001-library.json"
    ))
    .unwrap();
    let (_, imported, _) = library_from_export(&v).unwrap();
    imported.iter().map(|c| (c.id, c.name.clone())).collect()
}

/// A program the tests derive: a name, its arity and its answer (the oracle's reference).
struct Program {
    name: &'static str,
    f: fn(&[i64]) -> i64,
}

const TRAIN: &[Program] = &[
    Program {
        name: "x*x+1",
        f: |a| a[0] * a[0] + 1,
    },
    Program {
        name: "2x+1",
        f: |a| 2 * a[0] + 1,
    },
    Program {
        name: "(x+1)^2",
        f: |a| (a[0] + 1) * (a[0] + 1),
    },
    Program {
        name: "x(x+1)",
        f: |a| a[0] * (a[0] + 1),
    },
    Program {
        name: "(x+y)*2",
        f: |a| (a[0] + a[1]) * 2,
    },
    Program {
        name: "|x-y|+1",
        f: |a| (a[0] - a[1]).abs() + 1,
    },
    Program {
        name: "max(x,y)^2",
        f: |a| a[0].max(a[1]).pow(2),
    },
    Program {
        name: "x*y+1",
        f: |a| a[0] * a[1] + 1,
    },
];

/// Programs never seen in training.
const HELD_OUT: &[Program] = &[
    Program {
        name: "(x+1)*2",
        f: |a| (a[0] + 1) * 2,
    },
    Program {
        name: "2x^2",
        f: |a| 2 * a[0] * a[0],
    },
    Program {
        name: "min(x,y)+1",
        f: |a| a[0].min(a[1]) + 1,
    },
    Program {
        name: "(x+y)^2",
        f: |a| (a[0] + a[1]).pow(2),
    },
];

const BEAM: usize = 3000;
/// Steps one capability call may use.
const WORK: u64 = 1 << 9;

fn arity(p: &Program) -> usize {
    if p.name.contains('y') {
        2
    } else {
        1
    }
}

const TRAIN_1: &[i64] = &[3, 4, 5];
const TRAIN_2: &[[i64; 2]] = &[[3, 5], [7, 4]];
const TEST_1: &[i64] = &[8, 11];
const TEST_2: &[[i64; 2]] = &[[9, 4], [10, 13]];

fn inputs_of(p: &Program, train: bool) -> Vec<Vec<i64>> {
    match (arity(p), train) {
        (1, true) => TRAIN_1.iter().map(|&x| vec![x]).collect(),
        (1, false) => TEST_1.iter().map(|&x| vec![x]).collect(),
        (_, true) => TRAIN_2.iter().map(|x| x.to_vec()).collect(),
        (_, false) => TEST_2.iter().map(|x| x.to_vec()).collect(),
    }
}

/// A graph holding the library's Capability nodes, the inputs, constants 1 and 2, and a goal node.
struct Task {
    g: Graph,
    t: CycleTypes,
    inputs: Vec<NodeId>,
    consts: Vec<NodeId>,
    goal: NodeId,
    cands: CapabilityCandidates,
}

fn task(lib: &ModelLibrary, xs: &[i64]) -> Task {
    let (mut g, t) = graph();
    lib.write_nodes(&mut g).unwrap();
    let inputs = xs.iter().map(|&x| quantity(&mut g, &t, x)).collect();
    let consts = vec![constant(&mut g, &t, 1), constant(&mut g, &t, 2)];
    let goal = g.add_node(NodeKind::Goal, observed()).unwrap();
    let cands =
        capability_candidates(&g, lib, None, Domain::NonNegativeIntegers, WORK, 1 << 12).unwrap();
    Task {
        g,
        t,
        inputs,
        consts,
        goal,
        cands,
    }
}

type CapScorer<'a> = &'a dyn qlm_block::cycle::Scorer;

/// Runs the invoke cycle on `task` toward `want` (an oracle goal test), with `address` and the bounds given.
fn run(
    task: &mut Task,
    address: CapScorer,
    want: i64,
    top_caps: usize,
    beam: usize,
) -> CycleOutcome {
    let alu = alu();
    let bind = BindTable::new(0.5).unwrap();
    let inv = InvokeTransform {
        caps: &task.cands.caps,
        binding: qlm_block::cycle::Binding::Counted {
            address,
            bind: &bind,
            extra: None,
        },
        alu: &alu,
    };
    let test = move |g: &Graph, t: &CycleTypes, r: &[NodeId], _: &Partial| {
        if value(g, t, r[0]) == Some(want) {
            Verdict::Accept
        } else {
            Verdict::Continue
        }
    };
    let mut cfg = config(2, beam, Bindings::Distinct);
    cfg.step.invoke.top_caps = top_caps;
    let (inputs, consts) = (task.inputs.clone(), task.consts.clone());
    run_cycle(
        &mut task.g,
        &task.t,
        Some(task.goal),
        &inputs,
        &consts,
        &[&inv],
        &test,
        &cfg,
        None,
    )
    .unwrap()
}

/// The exhaustive search's Accepted chains (uniform address, every candidate, a beam covering every derivation of
/// two steps): the derivations that reach the answer.
fn accepted(lib: &ModelLibrary, p: &Program, xs: &[i64]) -> (Task, Vec<Chain>) {
    let mut task = task(lib, xs);
    let n = task.cands.caps.len();
    let uniform = uniform(n);
    let out = run(&mut task, &uniform, (p.f)(xs), n, BEAM);
    let chains = (out.chains.into_iter())
        .filter(|c| c.verdict == Verdict::Accept)
        .collect();
    (task, chains)
}

/// One step of an Accepted chain, as the address sees it: its features under every family and under the input
/// families only, the capability it used, and the candidates offered.
struct Step {
    all: Vec<String>,
    inputs_only: Vec<String>,
    capability: qlm_program::capability::Id,
    candidates: Vec<qlm_program::capability::Id>,
}

/// The steps of every Accepted chain of `programs` on their training (`train`) or held-out inputs.
fn steps(lib: &ModelLibrary, programs: &[Program], train: bool) -> Vec<Step> {
    let (all, inputs_only) = (all_families(), families(INPUT_FAMILIES));
    let mut out = Vec::new();
    for p in programs {
        for xs in inputs_of(p, train) {
            let (task, chains) = accepted(lib, p, &xs);
            assert!(!chains.is_empty(), "{} on {xs:?} is derivable", p.name);
            let candidates: Vec<_> = task.cands.caps.iter().map(|c| c.id).collect();
            for c in &chains {
                let rs = |f: &[String]| {
                    let (g, t) = (&task.g, &task.t.quantity);
                    records_from_chain(g, t, f, c, &task.inputs, &task.consts, Some(task.goal))
                        .unwrap()
                };
                for (a, b) in rs(&all).into_iter().zip(rs(&inputs_only)) {
                    assert_eq!(a.capability, b.capability);
                    out.push(Step {
                        all: a.features,
                        inputs_only: b.features,
                        capability: a.capability,
                        candidates: candidates.clone(),
                    });
                }
            }
        }
    }
    out
}

/// The training records and the held-out steps, computed once for every test of this file.
struct Evidence {
    train: Vec<Step>,
    same_programs: Vec<Step>,
    held_out_programs: Vec<Step>,
}

fn evidence() -> &'static Evidence {
    static E: std::sync::OnceLock<Evidence> = std::sync::OnceLock::new();
    E.get_or_init(|| {
        let lib = model_library();
        Evidence {
            train: steps(&lib, TRAIN, true),
            same_programs: steps(&lib, TRAIN, false),
            held_out_programs: steps(&lib, HELD_OUT, false),
        }
    })
}

fn records(steps: &[Step], inputs_only: bool) -> Vec<CapabilityRecord> {
    (steps.iter())
        .map(|s| CapabilityRecord {
            features: if inputs_only {
                s.inputs_only.clone()
            } else {
                s.all.clone()
            },
            capability: s.capability,
        })
        .collect()
}

fn fitted(inputs_only: bool) -> CapabilityAddress {
    let f = if inputs_only {
        families(INPUT_FAMILIES)
    } else {
        all_families()
    };
    fit_capability_address(&records(&evidence().train, inputs_only), 0.5, &f).unwrap()
}

/// The rank (1 = best; ties averaged) of each step's capability under `table`, against a uniform address. Returns
/// (mean fitted rank, mean uniform rank, top-1 fraction, top-3 fraction, steps, candidates).
fn ranks(steps: &[Step], table: &CapabilityAddress, inputs_only: bool) -> [f64; 6] {
    let (mut fitted, mut unif, mut top1, mut top3, mut k) = (0.0, 0.0, 0.0, 0.0, 0);
    for s in steps {
        let f = if inputs_only { &s.inputs_only } else { &s.all };
        let sc = table.log_scores(f, &s.candidates);
        let i = s
            .candidates
            .iter()
            .position(|&id| id == s.capability)
            .unwrap();
        let above = sc.iter().filter(|&&x| x > sc[i]).count() as f64;
        let ties = sc.iter().filter(|&&x| x == sc[i]).count() as f64;
        let rank = above + (ties + 1.0) / 2.0;
        k = s.candidates.len();
        fitted += rank;
        unif += (k as f64 + 1.0) / 2.0;
        top1 += f64::from(u8::from(rank <= 1.0));
        top3 += f64::from(u8::from(rank <= 3.0));
    }
    let n = steps.len() as f64;
    [fitted / n, unif / n, top1 / n, top3 / n, n, k as f64]
}

fn families(f: &[&str]) -> Vec<String> {
    f.iter().map(|s| s.to_string()).collect()
}

#[test]
fn the_candidates_are_the_capability_nodes() {
    let lib = model_library();
    let t = task(&lib, &[3]);
    let all = t.g.nodes_of(NodeKind::Capability);
    assert_eq!(all.len(), lib.len());
    assert_eq!(t.cands.nodes.len() + t.cands.not_callable.len(), all.len());
    // programs reading memory (lists) are named, not offered
    assert!(!t.cands.not_callable.is_empty());
    for (n, c) in t.cands.nodes.iter().zip(&t.cands.caps) {
        assert_eq!(lib.resolve_node(&t.g, *n), Some(&c.op));
    }
}

#[test]
fn unknown_and_foreign_nodes_are_refused() {
    let lib = model_library();
    let mut t = task(&lib, &[3]);
    let q = t.inputs[0];
    let e = capability_candidates(&t.g, &lib, Some(&[q]), Domain::Any, 1, 1).unwrap_err();
    assert!(e.contains("not a Capability node"), "{e}");
    // a Capability node naming a capability the library does not hold
    let n = t.g.add_node(NodeKind::Capability, observed()).unwrap();
    t.g.set_model_ref(n, qlm_block::state::ModelRef([7; 32]))
        .unwrap();
    let e = capability_candidates(&t.g, &lib, None, Domain::Any, 1, 1).unwrap_err();
    assert!(e.contains("does not hold"), "{e}");
}

#[test]
fn fitting_is_refused_on_bad_arguments() {
    let lib = model_library();
    let id = lib.ids().next().unwrap();
    let r = vec![CapabilityRecord {
        features: vec!["n:1".into()],
        capability: id,
    }];
    let all = all_families();
    assert!(fit_capability_address(&[], 0.5, &all).is_err());
    assert!(fit_capability_address(&r, 0.0, &all).is_err());
    assert!(fit_capability_address(&r, f64::NAN, &all).is_err());
    assert!(fit_capability_address(&r, 0.5, &families(&["nope"])).is_err());
    assert!(fit_capability_address(&r, 0.5, &families(&["goal", "goal"])).is_err());
    assert!(fit_capability_address(&r, 0.5, &[]).is_err());
    // a feature no given family emits
    assert!(fit_capability_address(&r, 0.5, &families(&["goal"])).is_err());
    assert!(fit_capability_address(&r, 0.5, &all).is_ok());
}

#[test]
fn fitted_from_accepted_chains_it_ranks_the_needed_capability_above_uniform() {
    let e = evidence();
    let (full, base) = (fitted(false), fitted(true));
    let by_name = names();
    let name = |id| {
        by_name
            .iter()
            .find(|(i, _)| *i == id)
            .map(|(_, n)| n.clone())
            .unwrap()
    };
    eprintln!(
        "fitted from {} Accepted-chain steps: {} capabilities, {} features; id {}",
        full.records(),
        full.capabilities().count(),
        full.vocabulary(),
        full.content_hex()
    );
    for (id, n) in full.capabilities() {
        eprintln!("  {n:4} {}", name(id));
    }
    let report = |what: &str, r: [f64; 6]| {
        eprintln!(
            "{what}: mean rank {:.2} vs uniform {:.2} (of {} candidates); top-1 {:.2}, top-3 {:.2}; {} steps",
            r[0], r[1], r[5], r[2], r[3], r[4]
        );
        r
    };
    let same = report(
        "held-out inputs, inputs + partial",
        ranks(&e.same_programs, &full, false),
    );
    let same_base = report(
        "held-out inputs, inputs only",
        ranks(&e.same_programs, &base, true),
    );
    let other = report(
        "held-out programs, inputs + partial",
        ranks(&e.held_out_programs, &full, false),
    );
    let other_base = report(
        "held-out programs, inputs only",
        ranks(&e.held_out_programs, &base, true),
    );
    // Naive Bayes counts correlated families (depth, state:results, prev:none) as independent evidence. A set
    // without the redundant ones, reported for comparison; it was chosen after seeing the full set's result.
    let lean = families(&[
        "inputs.count",
        "inputs.relations",
        "constants.count",
        "goal",
        "derivation.prev_op",
    ]);
    let project = |v: &[Step]| -> Vec<Step> {
        (v.iter())
            .map(|s| Step {
                all: s
                    .all
                    .iter()
                    .filter(|f| feature_in_families(f, &lean))
                    .cloned()
                    .collect(),
                inputs_only: vec![],
                capability: s.capability,
                candidates: s.candidates.clone(),
            })
            .collect()
    };
    let lean_table =
        fit_capability_address(&records(&project(&e.train), false), 0.5, &lean).unwrap();
    report(
        "held-out inputs, inputs + prev_op",
        ranks(&project(&e.same_programs), &lean_table, false),
    );
    report(
        "held-out programs, inputs + prev_op",
        ranks(&project(&e.held_out_programs), &lean_table, false),
    );
    // far above uniform on held-out inputs of the training programs, and above it on held-out programs
    assert!(same[0] < same[1] / 2.0, "{same:?}");
    assert!(other[0] < other[1], "{other:?}");
    // the partial-derivation features put the needed capability in the top 3 more often than the inputs alone
    assert!(same[3] > same_base[3], "{same:?} {same_base:?}");
    assert!(other[3] > other_base[3], "{other:?} {other_base:?}");
}

#[test]
fn the_fitted_scorer_names_the_table_by_its_own_content_id() {
    let lib = model_library();
    let table = fitted(false);
    let a = task(&lib, &[3, 4]);
    let types = a.t.quantity;
    let s = table.cycle_scorer(&types, Some(a.goal), &a.cands.caps);
    let want = qlm_program::capability::Id::from_bytes(table.content_id());
    assert_eq!(s.identity(), PolicyIdentity::Section(want));
    assert_eq!(table.policy_identity(), PolicyIdentity::Section(want));
    assert_eq!(
        want.to_string(),
        table.content_hex(),
        "the same id as the table's hex form"
    );
    assert_eq!(s.when(), StepScore::Proposal);
    // another table (fitted on the inputs alone) is another identity
    let other = fitted(true);
    assert_ne!(other.policy_identity(), table.policy_identity());
}

#[test]
fn the_fitted_scorer_reaches_held_out_inputs_under_tight_bounds() {
    let lib = model_library();
    let table = fitted(false);
    let (mut fit, mut unif, mut n) = (0, 0, 0);
    for p in TRAIN {
        for xs in inputs_of(p, false) {
            let want = (p.f)(&xs);
            let mut a = task(&lib, &xs);
            let caps = a.cands.caps.clone();
            let types = a.t.quantity;
            let s = table.cycle_scorer(&types, Some(a.goal), &caps);
            fit += usize::from(run(&mut a, &s, want, 3, 16).status == Status::Reached);
            let mut b = task(&lib, &xs);
            let u = uniform(b.cands.caps.len());
            unif += usize::from(run(&mut b, &u, want, 3, 16).status == Status::Reached);
            n += 1;
        }
    }
    eprintln!("top_caps 3, beam 16: fitted reached {fit}/{n}, uniform {unif}/{n}");
    assert!(fit > unif, "fitted {fit}, uniform {unif} of {n}");
}

#[test]
fn fitting_and_scoring_are_deterministic_and_round_trip() {
    let lib = model_library();
    let all = all_families();
    let rs = records(&evidence().train, false);
    let a = fit_capability_address(&rs, 0.5, &all).unwrap();
    let b = fit_capability_address(&rs, 0.5, &all).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.content_id(), b.content_id());
    // the smoothing is part of the identity
    let c = fit_capability_address(&rs, 1.0, &all).unwrap();
    assert_ne!(a.content_id(), c.content_id());
    // JSON round trip, the id checked
    let j = a.to_json();
    let back = CapabilityAddress::from_json(&j).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.content_id(), a.content_id());
    let mut bad = j.clone();
    bad["smoothing"] = serde_json::json!("0.25");
    assert!(CapabilityAddress::from_json(&bad)
        .unwrap_err()
        .contains("content id"));
    let mut bad = j.clone();
    bad["counts"]["nope:1"] = serde_json::json!({});
    assert!(CapabilityAddress::from_json(&bad).is_err());
    let mut bad = j.clone();
    bad["version"] = serde_json::json!(2);
    assert!(CapabilityAddress::from_json(&bad).is_err());
    // the id is required: without it, the tamper check could not run
    let mut bare = j.clone();
    bare.as_object_mut().unwrap().remove("id");
    assert!(CapabilityAddress::from_json(&bare)
        .unwrap_err()
        .contains("\"id\""));
    bare["smoothing"] = serde_json::json!("0.25");
    assert!(CapabilityAddress::from_json(&bare).is_err());
    // scores are a probability distribution over the candidates, the same every time
    let t = task(&lib, &[5]);
    let s1 = a
        .score_graph(&t.g, &t.t.quantity, Some(t.goal), &t.cands.caps)
        .unwrap();
    let s2 = a
        .score_graph(&t.g, &t.t.quantity, Some(t.goal), &t.cands.caps)
        .unwrap();
    assert_eq!(s1, s2);
    let z: f64 = s1.iter().map(|x| x.exp()).sum();
    assert!((z - 1.0).abs() < 1e-9, "{z}");
}

#[test]
fn the_address_over_capability_nodes_ranks_them_and_reads_nothing_else() {
    let lib = model_library();
    let table = fitted(false);
    let mut t = task(&lib, &[5]);
    let before = fingerprint(&t.g);
    let types = t.t.quantity;
    let a = CapabilityNodes {
        table: &table,
        library: &lib,
        types: &types,
        domain: Domain::NonNegativeIntegers,
        work: 1 << 12,
        store_bits: 1 << 12,
    };
    let goal = t.goal;
    let out = a.scores(&t.g, goal).unwrap();
    assert_eq!(fingerprint(&t.g), before, "addressing writes nothing");
    assert_eq!(out.len(), t.cands.nodes.len());
    assert!(out
        .iter()
        .all(|(n, _)| t.g.kind(*n) == Some(NodeKind::Capability)));
    assert!(out
        .windows(2)
        .all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0)));
    // its best node is the capability the table ranks first for this state
    let s = table
        .score_graph(&t.g, &types, Some(goal), &t.cands.caps)
        .unwrap();
    let best = (0..s.len())
        .max_by(|&i, &j| s[i].total_cmp(&s[j]).then(j.cmp(&i)))
        .unwrap();
    assert_eq!(out[0].0, t.cands.nodes[best]);
    // a graph whose nodes the library cannot resolve returns a candidate error
    let n = t.g.add_node(NodeKind::Capability, observed()).unwrap();
    t.g.set_model_ref(n, qlm_block::state::ModelRef([9; 32]))
        .unwrap();
    assert!(matches!(
        a.scores(&t.g, goal),
        Err(ScorerError::Candidates(_))
    ));
    assert!(matches!(
        a.scores(&t.g, goal),
        Err(ScorerError::Candidates(_))
    ));
}

#[test]
fn the_caller_vector_path_is_unchanged_and_the_graph_scores_feed_invoke_step() {
    // invoke_step with the graph-addressed vector is invoke_step with that vector given by the caller
    let lib = model_library();
    let table = fitted(false);
    let cfg = InvokeConfig {
        top_caps: 3,
        max_operands: 16,
        max_bindings: 64,
        bindings: Bindings::Distinct,
        require: None,
        write: true,
    };
    let bind = BindTable::new(0.5).unwrap();
    let step = |scores: Option<&[f64]>| {
        let mut t = task(&lib, &[5]);
        let types = t.t.quantity;
        let ops = operands(&t.g, &types, &|_| vec![]).unwrap();
        let s = match scores {
            Some(s) => s.to_vec(),
            None => table
                .score_graph(&t.g, &types, Some(t.goal), &t.cands.caps)
                .unwrap(),
        };
        let caps: Vec<Invocable> = t.cands.caps.clone();
        let out = invoke_step(
            &mut t.g,
            &types,
            t.goal,
            &caps,
            &s,
            &bind,
            &ops,
            &cfg,
            &alu(),
        )
        .unwrap();
        (out, fingerprint(&t.g), s)
    };
    let (a, ga, s) = step(None);
    let (b, gb, _) = step(Some(&s));
    assert_eq!(a, b);
    assert_eq!(ga, gb);
    assert!(!a.is_empty());
}

#[test]
fn the_goal_is_read_through_an_allow_list() {
    // a training caller who writes the answer's value (or any other attribute) on the goal leaks nothing: only the
    // goal's kind and its declared type are features
    let (mut g, t) = graph();
    let x = quantity(&mut g, &t, 4);
    let goal = g.add_node(NodeKind::Goal, observed()).unwrap();
    let fam = families(&["goal"]);
    let xs = [x];
    let view = |goal| StateView {
        inputs: &xs,
        constants: &[],
        steps: &[],
        results: &[],
        goal: Some(goal),
    };
    let bare = capability_features(&g, &t.quantity, &view(goal), &fam);
    assert_eq!(bare, ["goal:kind=goal"]);
    g.set_attr(goal, t.quantity.value, qlm_alu::Value::int(10))
        .unwrap();
    let other = g.types.id("answer_hint");
    g.set_attr(goal, other, qlm_alu::Value::int(1)).unwrap();
    assert_eq!(
        capability_features(&g, &t.quantity, &view(goal), &fam),
        bare
    );
    assert_eq!(GOAL_ATTRIBUTES, ["type"]);
    let ty = g.types.id("type");
    g.set_attr(goal, ty, qlm_alu::Value::int(0)).unwrap();
    assert_eq!(
        capability_features(&g, &t.quantity, &view(goal), &fam),
        ["goal:kind=goal", "goal:attr=type"]
    );
}

#[test]
fn graph_scores_ignore_expired_evidence_and_refuse_dependency_cycles() {
    let lib = model_library();
    let mut task = task(&lib, &[5]);
    let records: Vec<_> = task
        .cands
        .caps
        .iter()
        .take(2)
        .enumerate()
        .map(|(i, c)| CapabilityRecord {
            capability: c.id,
            features: vec![format!("state:results={i}")],
        })
        .collect();
    let table = fit_capability_address(&records, 0.5, &families(&["state"])).unwrap();
    let g = &mut task.g;
    let t = &task.t.quantity;
    let scores = |g: &Graph| table.score_graph(g, t, Some(task.goal), &task.cands.caps);
    let expected = scores(g).unwrap();
    let r = g.add_node(NodeKind::Result, observed()).unwrap();
    g.set_attr(r, t.value, qlm_alu::Value::int(12)).unwrap();
    let live = scores(g).unwrap();
    assert_ne!(live, expected);
    for name in [selection::names::EXPIRED, REJECTED] {
        let flag = g.types.id(name);
        g.set_attr(r, flag, qlm_alu::Value::Bool(true)).unwrap();
        assert_eq!(scores(g).unwrap(), expected);
        assert!(operands(g, t, &|_| vec![])
            .unwrap()
            .iter()
            .all(|o| o.node != r));
        g.set_attr(r, flag, qlm_alu::Value::Bool(false)).unwrap();
        assert_eq!(scores(g).unwrap(), live);
    }
    g.add_edge(r, t.derived_from, r, 1.0).unwrap();
    assert_eq!(
        scores(g),
        Err(selection::EligibilityError::Cycle { node: r })
    );
    let address = CapabilityNodes {
        table: &table,
        library: &lib,
        types: t,
        domain: Domain::NonNegativeIntegers,
        work: 1 << 12,
        store_bits: 1 << 12,
    };
    assert_eq!(
        address.scores(g, task.goal),
        Err(ScorerError::Eligibility(
            selection::EligibilityError::Cycle { node: r }
        ))
    );
    assert!(
        matches!(operands(g,t,&|_| vec![]), Err(selection::EligibilityError::Cycle { node }) if node == r)
    );
}

#[test]
fn repointing_a_mention_excludes_only_its_consumer_from_both_paths() {
    use identity::IdentityReason;
    let lib = model_library();
    let mut task = task(&lib, &[5, 5]);
    let records: Vec<_> = task
        .cands
        .caps
        .iter()
        .take(2)
        .enumerate()
        .map(|(i, c)| CapabilityRecord {
            capability: c.id,
            features: vec![format!("state:results={}", i + 1)],
        })
        .collect();
    let table = fit_capability_address(&records, 0.5, &families(&["state"])).unwrap();
    let g = &mut task.g;
    let t = &task.t.quantity;
    let scores = |g: &Graph| {
        table
            .score_graph(g, t, Some(task.goal), &task.cands.caps)
            .unwrap()
    };
    let m = task.inputs[0];
    let a = g.add_node(NodeKind::Result, observed()).unwrap();
    let b = g.add_node(NodeKind::Result, observed()).unwrap();
    let other = task.inputs[1];
    let identity = |mention, to| GraphWrite::Identity {
        mention: Place::Node(mention),
        candidates: vec![(Place::Node(to), 1.0, IdentityReason::Intervention)],
    };
    apply_writes(g, None, &[identity(m, a), identity(other, a)]).unwrap();
    let consume = |g: &mut Graph, source| {
        let node = g.add_node(NodeKind::Result, observed()).unwrap();
        g.set_attr(node, t.value, qlm_alu::Value::int(5)).unwrap();
        let writes = apply_writes(
            g,
            None,
            &[GraphWrite::Edge {
                from: Place::Node(node),
                relation: selection::names::DERIVED_FROM.into(),
                to: Place::Node(source),
                weight: 1.0,
            }],
        )
        .unwrap();
        assert_eq!(writes.pins.len(), 1);
        node
    };
    let independent = consume(g, other);
    let expected = scores(g);
    let consumer = consume(g, m);
    assert_ne!(scores(g), expected);
    assert!(operands(g, t, &|_| vec![])
        .unwrap()
        .iter()
        .any(|o| o.node == consumer));
    apply_writes(g, None, &[identity(m, b)]).unwrap();
    assert_eq!(scores(g), expected);
    let live = operands(g, t, &|_| vec![]).unwrap();
    assert!(live.iter().any(|o| o.node == independent));
    assert!(live.iter().all(|o| o.node != consumer));
}

#[path = "dependencies/capability_address.rs"]
mod dependencies;
