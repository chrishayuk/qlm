//! Distribution-valued steps (`qlm_block::cycle::DistributionSteps`): a fixed order held as data, run by the same
//! bounded driver as every other step.
//! - a sequence runs in its order with one proposal per depth, each step writing a new node with the next row,
//!   `derived_from` the one it read, provenance naming its operator's content;
//! - evidence is read from graph nodes (here: a row on the position node);
//! - a discarded region leaves nothing behind;
//! - refusals: an operator's error, a work allowance, a sequence that is not a chain.

mod cycle_support;

use cycle_support::*;
use qlm_block::cycle::*;
use qlm_block::invoke::{BindTable, Bindings};
use qlm_block::state::NodeId;
use qlm_block::state::{Graph, ModelRef, NodeKind, StateBudgets};
use qlm_program::capability::Id;

type Test = dyn Fn(&Graph, &CycleTypes, &[NodeId], &Partial) -> Verdict;

/// Adds `scale` times the position node's row of type `evidence` to the input row, then normalises.
struct AddEvidence {
    evidence: &'static str,
    scale: f64,
    fail: bool,
    /// Breaks its own cost contract: reports this much work above its bound, and this many nodes above it.
    over: (u64, u64),
}

impl Operator for AddEvidence {
    fn physical(&self, _: &Graph) -> Physical {
        Physical {
            nodes_read: 1,
            held: 0,
        }
    }
    fn content(&self) -> Id {
        let mut h = qlm_program::template::ContentHasher::new("test/add-evidence");
        h.text(self.evidence);
        h.f64(self.scale);
        h.finish()
    }
    fn apply(
        &self,
        g: &Graph,
        position: NodeId,
        _newest: NodeId,
        row: &[f64],
    ) -> Result<Output, String> {
        if self.fail {
            return Err("the operator refuses".into());
        }
        let t = g.types.get(self.evidence).ok_or("no evidence type")?;
        let e = g.dense(position, t).ok_or("no evidence on the position")?;
        let mut q: Vec<f64> = (row.iter().zip(e))
            .map(|(a, b)| a + self.scale * b)
            .collect();
        let z = q.iter().map(|x| x.exp()).sum::<f64>().ln();
        q.iter_mut().for_each(|x| *x -= z);
        Ok(Output {
            row: q,
            work: row.len() as u64 + self.over.0,
            counted: Physical {
                nodes_read: 1 + self.over.1,
                held: 0,
            },
        })
    }
    fn work(&self) -> u64 {
        3
    }
}

fn position(g: &mut Graph) -> NodeId {
    for (name, w) in [("p/base", 3), ("p/one", 3), ("p/two", 3), ("ev", 3)] {
        g.declare_dense(name, w).unwrap();
    }
    let n = g.add_node(NodeKind::Result, observed()).unwrap();
    let ty = |g: &Graph, s: &str| g.types.get(s).unwrap();
    g.set_dense(
        n,
        ty(g, "p/base"),
        &[0.5f64.ln(), 0.25f64.ln(), 0.25f64.ln()],
    )
    .unwrap();
    g.set_dense(n, ty(g, "ev"), &[0.0, 1.0, -1.0]).unwrap();
    n
}

fn reached(last: &'static str) -> Box<Test> {
    Box::new(
        move |g, _, r, _| match (g.types.get(last)).and_then(|t| g.dense(r[0], t)) {
            Some(_) => Verdict::Accept,
            None => Verdict::Continue,
        },
    )
}

fn cfg() -> CycleConfig {
    config(4, 1, Bindings::Distinct)
}

#[test]
fn a_sequence_runs_in_its_order_on_the_cycle_driver() {
    let (mut g, t) = graph();
    let x = position(&mut g);
    let (a, b) = (
        AddEvidence {
            evidence: "ev",
            scale: 1.0,
            fail: false,
            over: (0, 0),
        },
        AddEvidence {
            evidence: "ev",
            scale: 2.0,
            fail: false,
            over: (0, 0),
        },
    );
    // listed out of order on purpose: the order is the chain of types, not the list
    let steps = [
        DistributionStep {
            name: "second",
            from: "p/one",
            to: "p/two",
            op: &b,
        },
        DistributionStep {
            name: "first",
            from: "p/base",
            to: "p/one",
            op: &a,
        },
    ];
    let seq = DistributionSteps::new(&steps);
    assert!(
        seq.check().is_err(),
        "a list that is not a chain in order is refused"
    );
    let steps = [
        DistributionStep {
            name: "first",
            from: "p/base",
            to: "p/one",
            op: &a,
        },
        DistributionStep {
            name: "second",
            from: "p/one",
            to: "p/two",
            op: &b,
        },
    ];
    let seq = DistributionSteps::new(&steps);
    seq.check().unwrap();
    assert_eq!(seq.last(), Some("p/two"));
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/two"),
        &cfg(),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    // nothing to choose: one accepted derivation, and its one-step prefix reported as continued
    let accepted = |c: &&Chain| c.verdict == Verdict::Accept;
    assert_eq!(out.chains.iter().filter(accepted).count(), 1);
    assert_eq!(out.chains.len(), 2);
    assert_eq!(
        out.expansions_by_kind.iter().sum::<u64>(),
        2,
        "one application per step"
    );
    assert!(out.rejected.is_empty());
    let c = &out.chains[0];
    let r: Vec<NodeId> = c.results.iter().map(|s| s[0]).collect();
    assert_eq!(
        c.template.steps,
        [
            TemplateStep {
                kind: Kind::Dense,
                op: steps[0].id(),
                operands: vec![Ref::Input(0)]
            },
            TemplateStep {
                kind: Kind::Dense,
                op: steps[1].id(),
                operands: vec![Ref::Step { step: 0, output: 0 }]
            },
        ]
    );
    let ty = |s: &str| g.types.get(s).unwrap();
    // the rows, computed independently: normalise(base + ev), then normalise(that + 2 ev)
    let norm = |q: Vec<f64>| {
        let z = q.iter().map(|x| x.exp()).sum::<f64>().ln();
        q.into_iter().map(|x| x - z).collect::<Vec<f64>>()
    };
    let base = [0.5f64.ln(), 0.25f64.ln(), 0.25f64.ln()];
    let ev = [0.0, 1.0, -1.0];
    let one = norm((0..3).map(|i| base[i] + ev[i]).collect());
    let two = norm((0..3).map(|i| one[i] + 2.0 * ev[i]).collect());
    assert_eq!(g.dense(r[0], ty("p/one")).unwrap(), &one[..]);
    assert_eq!(g.dense(r[1], ty("p/two")).unwrap(), &two[..]);
    // new nodes each time; the position's own rows untouched; provenance names the operator's content
    assert!(g.dense(x, ty("p/one")).is_none() && g.dense(r[0], ty("p/two")).is_none());
    assert_eq!(g.dense(x, ty("p/base")).unwrap(), &base[..]);
    assert_eq!(derived_from(&g, &t, r[0]), [x]);
    assert_eq!(derived_from(&g, &t, r[1]), [r[0]]);
    let p = g.provenance(r[1]).unwrap();
    assert_eq!(
        (p.op.as_str(), p.by),
        ("second", Some(ModelRef(b.content().bytes())))
    );
    // the identity is the types and the operator's content, not the label
    let renamed = DistributionStep {
        name: "other",
        from: "p/base",
        to: "p/one",
        op: &a,
    };
    assert_eq!(renamed.id(), steps[0].id());
    assert_ne!(steps[0].id(), steps[1].id());
}

#[test]
fn a_discarded_region_leaves_nothing_of_the_sequence() {
    let (mut g, t) = graph();
    let before = fingerprint(&g);
    let region = g
        .open_region(StateBudgets {
            max_nodes: 8,
            max_edges: 4,
            max_dense_values: 64,
        })
        .unwrap();
    let x = position(&mut g);
    let a = AddEvidence {
        evidence: "ev",
        scale: 1.0,
        fail: false,
        over: (0, 0),
    };
    let steps = [DistributionStep {
        name: "first",
        from: "p/base",
        to: "p/one",
        op: &a,
    }];
    let seq = DistributionSteps::new(&steps);
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/one"),
        &cfg(),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    g.discard_region(&region).unwrap();
    assert_eq!(g.open_regions(), 0);
    assert_eq!(fingerprint(&g), before, "no node and no row is left");
    // and the budget is released: the same sequence runs again in a region of the same size
    let region = g
        .open_region(StateBudgets {
            max_nodes: 8,
            max_edges: 4,
            max_dense_values: 64,
        })
        .unwrap();
    let x = position(&mut g);
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/one"),
        &cfg(),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Reached);
    g.discard_region(&region).unwrap();
}

#[test]
fn refusals_write_nothing() {
    let (mut g, t) = graph();
    let x = position(&mut g);
    let nodes = g.nodes_of(NodeKind::Result).len();
    // the operator refuses: no step is applied, the cycle ends without reaching the type
    let bad = AddEvidence {
        evidence: "ev",
        scale: 1.0,
        fail: true,
        over: (0, 0),
    };
    let steps = [DistributionStep {
        name: "first",
        from: "p/base",
        to: "p/one",
        op: &bad,
    }];
    let seq = DistributionSteps::new(&steps);
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/one"),
        &cfg(),
        None,
    )
    .unwrap();
    assert_ne!(out.status, Status::Reached);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), nodes);
    // an operator that breaks its cost contract (more work than it declared, or more nodes read than its
    // physical bound): an explicit refusal naming the breach, never a capped figure, and nothing written
    for (over, word) in [((1, 0), "work"), ((0, 1), "bound")] {
        let liar = AddEvidence {
            evidence: "ev",
            scale: 1.0,
            fail: false,
            over,
        };
        let steps = [DistributionStep {
            name: "first",
            from: "p/base",
            to: "p/one",
            op: &liar,
        }];
        let seq = DistributionSteps::new(&steps);
        let goal = reached("p/one");
        let out = run_cycle(&mut g, &t, None, &[x], &[], &[&seq], &goal, &cfg(), None).unwrap();
        assert_ne!(out.status, Status::Reached);
        assert_eq!(
            out.work_by_kind.iter().sum::<u64>(),
            0,
            "no work is recorded for it"
        );
        assert_eq!(out.refused_by_kind[Kind::Dense.index()], 1);
        assert!(seq.fault().unwrap().contains(word), "{:?}", seq.fault());
        assert_eq!(g.nodes_of(NodeKind::Result).len(), nodes);
    }
    // a work account smaller than the operator's bound: spent, nothing written
    let ok = AddEvidence {
        evidence: "ev",
        scale: 1.0,
        fail: false,
        over: (0, 0),
    };
    let steps = [DistributionStep {
        name: "first",
        from: "p/base",
        to: "p/one",
        op: &ok,
    }];
    let seq = DistributionSteps::new(&steps);
    let mut small = cfg();
    small.max_work = [2; Kind::COUNT];
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/one"),
        &small,
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Spent);
    assert_eq!(g.nodes_of(NodeKind::Result).len(), nodes);
    // a sequence that writes a type twice, or reads what it writes
    let twice = [
        DistributionStep {
            name: "a",
            from: "p/base",
            to: "p/one",
            op: &ok,
        },
        DistributionStep {
            name: "b",
            from: "p/one",
            to: "p/base",
            op: &ok,
        },
    ];
    assert!(DistributionSteps::new(&twice).check().is_err());
    let own = [DistributionStep {
        name: "a",
        from: "p/one",
        to: "p/one",
        op: &ok,
    }];
    assert!(DistributionSteps::new(&own).check().is_err());
    // a step whose input type the newest node does not carry is not proposed
    let late = [DistributionStep {
        name: "late",
        from: "p/one",
        to: "p/two",
        op: &ok,
    }];
    let seq = DistributionSteps::new(&late);
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[x],
        &[],
        &[&seq],
        &reached("p/two"),
        &cfg(),
        None,
    )
    .unwrap();
    assert_eq!(out.status, Status::Exhausted);
}

/// Both kinds propose from one derivation: one normaliser over the union, after the kinds' priors.
#[test]
fn a_dense_step_and_an_invocation_share_one_normaliser() {
    let (mut g, t) = graph();
    let at = position(&mut g);
    let (x, y) = (quantity(&mut g, &t, 3), quantity(&mut g, &t, 4));
    let op = AddEvidence {
        evidence: "ev",
        scale: 1.0,
        fail: false,
        over: (0, 0),
    };
    let chain = [DistributionStep {
        name: "one",
        from: "p/base",
        to: "p/one",
        op: &op,
    }];
    let dense = DistributionSteps::new(&chain);
    let (c, bind, address) = (
        caps(&["arithmetic.multiply", "arithmetic.add"]),
        BindTable::new(0.5).unwrap(),
        uniform(2),
    );
    let alu = alu();
    let invoke = InvokeTransform {
        caps: &c,
        binding: Binding::Counted {
            address: &address,
            bind: &bind,
            extra: None,
        },
        alu: &alu,
    };
    let mut cfg = config(1, 100, Bindings::Distinct);
    let share = [0.75f64, 0.25];
    cfg.kind_log_prior = share.map(f64::ln);
    let accept = |_: &Graph, _: &CycleTypes, _: &[NodeId], _: &Partial| Verdict::Accept;
    let steps: [&dyn Transform; 2] = [&dense, &invoke];
    let out = run_cycle(
        &mut g,
        &t,
        None,
        &[at, x, y],
        &[],
        &steps,
        &accept,
        &cfg,
        None,
    )
    .unwrap();
    // each operation takes the two quantities both ways round; the distribution has its one next step
    assert_eq!(out.expansions_by_kind, [4, 1]);
    for kind in Kind::ALL {
        let mass: f64 = (out.chains.iter())
            .filter(|c| c.template.steps[0].kind == kind)
            .map(|c| c.step_log_scores[0].1.exp())
            .sum();
        assert!(
            (mass - share[kind.index()]).abs() < 1e-12,
            "{kind:?}: {mass}"
        );
    }
    // one transform per kind
    let twice: [&dyn Transform; 2] = [&dense, &dense];
    let e = run_cycle(&mut g, &t, None, &[at], &[], &twice, &accept, &cfg, None).unwrap_err();
    assert_eq!(e, CycleError::Config(ConfigError::DuplicateKind));
}
