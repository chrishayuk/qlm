//! Contract probe only. Supplied relationships and likelihoods, no fitted policy.
//! Exercise existing Address, Selection and graph writes. No production lifecycle changes.
use super::{Empty, Opens, ReadProposal, Reduction, Scale, Selection};
use crate::cycle::{apply_writes, GraphWrite, Place};
use crate::mix::Floor;
use qlm_wgraph::basics::{NodeId, TypeId};
use qlm_wgraph::policies::{Combine, EdgeScore, ReadAddress, Relations, Walk};
use qlm_wgraph::{Graph, Mode, NodeKind, Predict, Provenance, StateBudgets};

fn follow(g: &Graph, at: NodeId, relations: &[TypeId]) -> Vec<(NodeId, f64)> {
    Walk {
        starts: &[at],
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Only(relations),
        through: None,
        scoring: EdgeScore::Weight,
    }
    .scores(g, at)
    .unwrap()
}

fn sole(g: &Graph, at: NodeId, relations: &[TypeId]) -> NodeId {
    let edges = follow(g, at, relations);
    assert_eq!(edges.len(), 1);
    edges[0].0
}

#[test]
fn observing_one_surface_keeps_two_bound_actions_until_later_evidence() {
    let mut g = Graph::new(&[], vec![], vec![], 0, true, Predict::Final);
    g.set_state_budgets(StateBudgets {
        max_nodes: 24,
        max_edges: 32,
        max_dense_values: 0,
    });
    let [pending, from, to, surface, next, support, points, version] = [
        "pending", "from", "to", "surface", "next", "support", "points", "version",
    ]
    .map(|s| g.types.id(s));
    // One shared observable, two incompatible successor states and two later cues.
    for id in [0, 1, 2, 3, 4] {
        g.add(id);
    }
    let [root, a, b, x, y] = [
        NodeKind::Event,
        NodeKind::Event,
        NodeKind::Event,
        NodeKind::Entity,
        NodeKind::Entity,
    ]
    .map(|kind| {
        g.add_node(
            kind,
            Provenance {
                mode: Mode::Observed,
                by: None,
                op: "fixture".into(),
            },
        )
        .unwrap()
    });
    for (n, r, m, w) in [
        (root, pending, a, 0.5),
        (root, pending, b, 0.5),
        (a, from, x, 1.),
        (b, to, y, 1.),
        (x, surface, 0, 1.),
        (y, surface, 0, 1.),
        (x, next, 1, 1.),
        (y, next, 2, 1.),
        (3, support, x, 0.75),
        (3, support, y, 0.25),
        (4, support, x, 0.25),
        (4, support, y, 0.75),
    ] {
        g.add_edge(n, r, m, w).unwrap();
    }
    let selection = Selection {
        opens: Opens::Always,
        floor: Floor::None,
        empty: Empty::Skip,
    };
    // Keep each branch's role local. Only gather at the observable id.
    let row = |g: &Graph, at, rel| {
        let terms = follow(g, at, &[pending])
            .into_iter()
            .map(|(action, p)| {
                let bound = sole(g, action, &[from, to]);
                let token = sole(g, bound, &[rel]);
                (usize::try_from(g.token(token).unwrap()).unwrap(), p)
            })
            .collect();
        let proposal = ReadProposal::new(1., terms, Scale::Gate).unwrap();
        selection.apply(&[-3_f64.ln(); 3], Some(&proposal)).unwrap()
    };
    let predicted = row(&g, root, surface);
    assert_eq!(predicted, [0., f64::NEG_INFINITY, f64::NEG_INFINITY]);
    // Both paths emit id 0 with certainty. Observing it leaves their odds unchanged.
    let emitted = g.len();
    g.add(predicted.iter().position(|&v| v == 0.).unwrap() as i64);
    let retain = |g: &mut Graph, at, previous, weights: Vec<(NodeId, f64)>| {
        let writes: Vec<_> = weights
            .into_iter()
            .map(|(dst, w)| (pending, dst, w))
            .chain([(version, previous, 1.)])
            .map(|(rel, dst, weight)| GraphWrite::Edge {
                from: Place::Node(at),
                relation: g.types.name(rel).into(),
                to: Place::Node(dst),
                weight,
                replace: false,
            })
            .collect();
        apply_writes(g, Some(at), &writes).unwrap();
    };
    let prior = follow(&g, root, &[pending]);
    let compatible: Vec<_> = prior
        .iter()
        .copied()
        .filter(|&(n, _)| {
            let source = sole(&g, n, &[from, to]);
            g.token(sole(&g, source, &[surface])) == g.token(emitted)
        })
        .collect();
    assert_eq!(compatible.len(), 2);
    retain(&mut g, emitted, root, compatible);
    assert_eq!(follow(&g, emitted, &[pending]), prior);
    assert_eq!(
        row(&g, emitted, next),
        [f64::NEG_INFINITY, 0.5_f64.ln(), 0.5_f64.ln()]
    );
    let later = g.len();
    g.add(5);
    g.set_edge(later, points, 3, 1.).unwrap();
    // Counterfactuals start from the identical observed prefix. Only the cue edge changes.
    for (cue, winner, loser, id) in [(3, a, b, 1), (4, b, a, 2)] {
        let mut branch = g.clone();
        branch.set_edge(later, points, cue, 1.).unwrap();
        let evidence = follow(&branch, sole(&branch, later, &[points]), &[support]);
        let actions = follow(&branch, emitted, &[pending]);
        let terms = actions.iter().enumerate().map(|(i, &(n, _))| {
            let bound = sole(&branch, n, &[from, to]);
            let likelihood = evidence.iter().find(|e| e.0 == bound).unwrap().1;
            (i, likelihood.ln())
        });
        let lp = Reduction::LogScore
            .apply(actions.iter().map(|e| e.1.ln()).collect(), terms, None)
            .unwrap();
        retain(
            &mut branch,
            later,
            emitted,
            actions
                .iter()
                .zip(lp)
                .map(|(e, p)| (e.0, p.exp()))
                .collect(),
        );
        let posterior = follow(&branch, later, &[pending]);
        assert_eq!(posterior.len(), 2);
        assert_eq!((posterior[0].0, posterior[1].0), (winner, loser));
        let out = row(&branch, later, next);
        assert!((out[id].exp() - 0.75).abs() < 1e-14);
        assert!((out[3 - id].exp() - 0.25).abs() < 1e-14);
        // Change only the losing branch's future. No cross-branch write or re-binding.
        let other = sole(&branch, loser, &[from, to]);
        branch.set_edge(other, next, 0, 1.).unwrap();
        let changed = row(&branch, later, next);
        assert_eq!(changed[id], out[id]);
        assert_eq!(changed[3 - id], f64::NEG_INFINITY);
        assert_eq!(changed[0], out[3 - id]);
        assert_eq!(sole(&branch, later, &[version]), emitted);
        assert_eq!(follow(&branch, emitted, &[pending]), prior);
        assert_eq!(sole(&branch, a, &[from]), x);
        assert_eq!(sole(&branch, b, &[to]), y);
    }
}
