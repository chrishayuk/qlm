//! Supplied emission data on a synthetic composed session. A test-only operator uses
//! the existing proposal, graph addressing and push lifecycle. No private session state.
use qlm_block::compose::edit_request::GraphEditRequest;
use qlm_block::compose::*;
use qlm_block::cycle::selection::Empty;
use qlm_block::cycle::{
    GraphWrite, Opens, Operator, Output, Physical, Place, ReadProposal, Scale, Selection,
    Settlement,
};
use qlm_block::mix::Floor;
use qlm_block::{bench_data, Policy};
use qlm_program::capability::Id;
use qlm_wgraph::policies::{Combine, EdgeScore, ReadAddress, Relations, Walk};
use qlm_wgraph::Graph;
use std::sync::Arc;

const LIVE: &str = "fixture/live";
const PREVIOUS: &str = "fixture/previous";
const COMMON: u32 = 7;
const RARE: u32 = 8;
const OTHER: u32 = 9;

struct Supplied {
    // Observation likelihoods by source symbol, fixed before the session.
    rows: Vec<Vec<f64>>,
}

fn active(g: &Graph, at: usize) -> Vec<(usize, f64)> {
    let Some(rel) = g.types.get(LIVE) else {
        return vec![];
    };
    Walk {
        starts: &[at],
        exclude: &[],
        second: None,
        combine: Combine::Max,
        relations: Relations::Only(&[rel]),
        through: None,
        scoring: EdgeScore::Weight,
    }
    .scores(g, at)
    .unwrap()
}

impl Supplied {
    fn emissions(&self, g: &Graph, n: usize) -> &[f64] {
        &self.rows[usize::try_from(g.token(n).unwrap()).unwrap()]
    }
}

impl Operator for Supplied {
    fn content(&self) -> Id {
        let mut h = qlm_program::template::ContentHasher::new("fixture/deferred-session/1");
        for &x in self.rows.iter().flatten() {
            h.f64(x);
        }
        h.finish()
    }
    fn derived_types(&self) -> Vec<String> {
        vec![LIVE.into(), PREVIOUS.into()]
    }
    fn work(&self) -> u64 {
        (2 * self.rows.len() + 4) as u64
    }
    fn physical(&self, _: &Graph) -> Physical {
        Physical {
            nodes_read: 3,
            held: self.work(),
        }
    }
    fn token_room(&self) -> (usize, usize) {
        (0, 3)
    }
    fn apply(&self, g: &Graph, _: usize, _: usize, row: &[f64]) -> Result<Output, String> {
        let sources = g
            .token_nodes()
            .last()
            .map(|&n| active(g, n))
            .unwrap_or_default();
        let p = if sources.is_empty() {
            None
        } else {
            let mut terms = vec![];
            for (n, w) in sources {
                for (id, &p) in self.emissions(g, n).iter().enumerate() {
                    if p > 0. {
                        terms.push((id, w * p));
                    }
                }
            }
            Some(ReadProposal::new(1., terms, Scale::Gate).unwrap())
        };
        let select = Selection {
            opens: Opens::Always,
            floor: Floor::None,
            empty: Empty::Skip,
        };
        Ok(Output {
            row: select.apply(row, p.as_ref()).map_err(|e| e.to_string())?,
            work: self.work(),
            counted: self.physical(g),
        })
    }
    fn settle(&self, g: &Graph, _: usize, word: u32) -> Result<Option<Settlement>, String> {
        let Some(&prev) = g.token_nodes().last() else {
            return Ok(None);
        };
        let edge = |name: &str, to, weight| GraphWrite::Edge {
            from: Place::Token,
            relation: name.into(),
            to,
            weight,
        };
        // Seed two occurrence witnesses once. All later steps use only the preceding
        // posterior and its bound graph nodes, never a text scan or reconstruction.
        let writes = if g.token_nodes().len() == 1 {
            vec![
                edge(LIVE, Place::Node(prev), 0.99),
                edge(LIVE, Place::Token, 0.01),
            ]
        } else {
            let mut weights = active(g, prev);
            for (n, w) in &mut weights {
                *w *= self.emissions(g, *n)[word as usize];
            }
            let z: f64 = weights.iter().map(|e| e.1).sum();
            if z <= 0. {
                return Err("unsupported observation".into());
            }
            let mut writes = vec![edge(PREVIOUS, Place::Node(prev), 1.)];
            writes.extend(
                weights
                    .into_iter()
                    .filter(|e| e.1 > 0.)
                    .map(|(n, w)| edge(LIVE, Place::Node(n), w / z)),
            );
            writes
        };
        Ok(Some(Settlement {
            rows: vec![],
            writes,
        }))
    }
}

#[test]
fn rare_witness_survives_live_pushes_edit_and_replay() {
    let m = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let end = m.end() as u32;
    let mut rows = vec![vec![0.; m.v1()]; m.v1()];
    // Likelihood ratio 99² takes prior odds of 1:99 to posterior odds of 99:1.
    for (source, low, high) in [(5, RARE, OTHER), (6, OTHER, RARE)] {
        rows[source][COMMON as usize] = 0.5;
        rows[source][end as usize] = 0.1;
        rows[source][low as usize] = 0.4 / 9802.;
        rows[source][high as usize] = 0.4 * 9801. / 9802.;
    }
    let step = PlacedStep {
        rows: false,
        reads: vec![],
        name: "deferred".into(),
        from: "prediction/deferred/below".into(),
        to: "prediction/deferred".into(),
        op: StepOperator::Other(Arc::new(Supplied { rows })),
    };
    // A name and policy ID need not identify a placement. Observe both
    // instances at the same boundary, even where they leave the row unchanged.
    let repeated = Composition::new(
        ComposeConfig {
            end,
            unk: None,
            stages: vec![],
            spell: None,
            top: vec![],
        },
        ComposeData {
            order: order_of(0, [(Some(0), step.clone()), (Some(0), step.clone())]).unwrap(),
            ..Default::default()
        },
        m.v1(),
    )
    .unwrap();
    let mut dup = repeated.session(m.clone(), Policy::Threshold, 32).unwrap();
    let (_, report) = dup.next_with_evidence().unwrap();
    assert_eq!(report, dup.evidence(0).unwrap());
    let gaps = report.uncovered_steps;
    assert_eq!(gaps.len(), 2);
    assert_eq!((gaps[0].index, gaps[1].index), (0, 1));
    assert_eq!(gaps[0].step, gaps[1].step);
    assert_eq!(gaps[0].policy_id, gaps[1].policy_id);
    let data = ComposeData {
        order: order_of(0, [(Some(0), step)]).unwrap(),
        ..Default::default()
    };
    let c = Composition::new(
        ComposeConfig {
            end,
            unk: None,
            stages: vec![],
            spell: None,
            top: vec![],
        },
        data,
        m.v1(),
    )
    .unwrap();
    let mut s = c.session(m, Policy::Threshold, 32).unwrap();
    let start = s.epoch();
    for w in [5, 6, COMMON, COMMON, end] {
        s.push(w).unwrap();
    }
    let (a, b, old) = {
        let g = s.document().graph();
        let t = g.token_nodes();
        (t[0], t[1], t[4])
    };
    let check = |g: &Graph, at, winner, loser| {
        let v = active(g, at);
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].0, v[1].0), (winner, loser));
        assert!((v[0].1 - 0.99).abs() < 1e-12 && (v[1].1 - 0.01).abs() < 1e-12);
    };
    check(&s.document().graph(), old, a, b);
    let (before, report) = s.next_with_evidence().unwrap();
    assert_eq!(report, s.evidence(s.pushed()).unwrap());
    assert_eq!(report.uncovered_steps.len(), 1);
    let gap = &report.uncovered_steps[0];
    assert_eq!(gap.family, Family::Other);
    assert_eq!(gap.step, "deferred");
    assert!(report
        .refused
        .contains(&EvidenceRefusal::NotCovered(Family::Other)));
    assert!(before[RARE as usize] < before[OTHER as usize]);
    let observed = s.push(RARE).unwrap();
    assert_eq!(observed.to_bits(), before[RARE as usize].to_bits());
    let after = s.next_log_probs().unwrap().to_vec();
    assert!(after[RARE as usize] > after[OTHER as usize]);
    let latest = *s.document().graph().token_nodes().last().unwrap();
    {
        let g = s.document().graph();
        let previous = g.types.get(PREVIOUS).unwrap();
        for pair in g.token_nodes()[1..].windows(2) {
            let links = g.edges(pair[1], previous);
            assert_eq!(links.len(), 1);
            assert_eq!(links[0].dst, pair[0]);
        }
        for &t in &g.token_nodes()[1..5] {
            check(&g, t, a, b);
        }
    }
    check(&s.document().graph(), latest, b, a);
    check(&s.document().graph(), old, a, b);
    assert_eq!(s.epoch(), start);
    // The reversal already occurred. Replay is only an independent verification.
    assert_eq!(s.replay_difference().unwrap(), None);
    s.apply_graph_edit(GraphEditRequest::TokenSet { node: b, token: 5 })
        .unwrap();
    let changed = s.next_log_probs().unwrap().to_vec();
    assert!(changed[RARE as usize] < changed[OTHER as usize]);
    // The edit replays the authoritative history with two identical likelihood rows.
    // The evidence now has ratio one. Neither source occurrence may disappear.
    assert_ne!(s.epoch(), start);
    {
        let g = s.document().graph();
        let ids = g.token_nodes();
        check(&g, ids[5], ids[0], ids[1]);
    }
    assert_eq!(s.replay_difference().unwrap(), None);
    s.apply_graph_edit(GraphEditRequest::TokenSet { node: b, token: 6 }.at(start))
        .unwrap();
    assert_eq!(
        s.next_log_probs()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        after.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(s.replay_difference().unwrap(), None);
}

#[path = "dependencies/panel.rs"]
mod dependency_panel;

/// Only this supplied fixture owns likelihoods. Check the ordinary
/// composition's retention boundary through END and another observation.
#[test]
fn dependency_deferred() {
    use dependency_panel::{bits, probe, Rows};
    let m = Arc::new(bench_data::model(bench_data::Sizes::SMALL, false, 21));
    let end = m.end() as u32;
    let run = |&rare: &f64| -> Result<Rows, String> {
        let mut rows = vec![vec![0.; m.v1()]; m.v1()];
        for (source, r) in [(5, 0.4 / 9802.), (6, rare)] {
            rows[source][COMMON as usize] = 0.5;
            rows[source][end as usize] = 0.1;
            rows[source][RARE as usize] = r;
            rows[source][OTHER as usize] = 0.4 - r;
        }
        let step = PlacedStep {
            rows: false,
            reads: vec![],
            name: "deferred".into(),
            from: "prediction/deferred/below".into(),
            to: "prediction/deferred".into(),
            op: StepOperator::Other(Arc::new(Supplied { rows })),
        };
        let c = Composition::new(
            ComposeConfig {
                end,
                unk: None,
                stages: vec![],
                spell: None,
                top: vec![],
            },
            ComposeData {
                order: order_of(0, [(Some(0), step)]).unwrap(),
                ..Default::default()
            },
            m.v1(),
        )?;
        let mut s = c.session(m.clone(), Policy::Threshold, 32)?;
        let mut witnesses = vec![];
        for id in [5, 6, COMMON, COMMON, end, RARE] {
            s.push(id)?;
            let g = s.document().graph();
            let n = *g.token_nodes().last().unwrap();
            witnesses.push(n as u64);
            witnesses.extend(
                active(&g, n)
                    .iter()
                    .flat_map(|(id, p)| [*id as u64, p.to_bits()]),
            );
        }
        let out = bits(&s.next_log_probs()?);
        assert_eq!(s.replay_difference().unwrap(), None);
        Ok((witnesses, out))
    };
    assert_eq!(
        probe(
            "B5.7",
            "supplied.rare",
            &(0.4 * 9801. / 9802.),
            [0., 0.399, 0.2],
            |x, v| *x = v,
            run
        ),
        ["both"; 3]
    );
}
