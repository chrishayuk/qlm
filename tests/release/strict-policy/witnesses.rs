// Supplied graph controls in occurrence::reuse::tests. Each pair reads
// the same stored depth-two relation before projecting its own evidence.
use crate::copy_read::{CopyParams, CopyRead, Reading as CopyReading};
use crate::cycle::Operator;
use qlm_wgraph::basics::NodeId;
use qlm_wgraph::{Mode, NodeKind, Predict, Provenance};
use std::sync::Arc;

// A single zero address on every Token gives equal place scores.
// These are fixed test inputs, with observed successors enabled.
fn supplied_copy() -> CopyRead {
    CopyRead::new(Arc::new(CopyParams {
        words: WIDTH,
        unknown: UNKNOWN_ID,
        sources: vec![Mode::Observed],
        state: 1,
        mean: vec![0.],
        projection: vec![1.],
        k: 1,
        address: vec![1., 0.],
        a: 1,
        feature_mean: vec![0.; 5],
        feature_scale: vec![1.; 5],
        gate: vec![0., 0.1, 0.1, 0.1, 0.5, 0.1],
        logit_clip: 30.,
        threshold: 0.5,
        rates: vec![0.5],
        delta_clip: 10.,
        copy_floor: 1e-4,
        entropy_floor: -700.,
        tiny: 1e-300,
        max_words: 16,
        state_row: "block.x".into(),
        evidence_row: "prediction/below".into(),
        label: "copy".into(),
        fitted_under: crate::copy_read::COPY_READ_SEMANTICS.into(),
    }))
    .unwrap()
}
fn origin(mode: Mode) -> Provenance {
    Provenance {
        mode,
        by: None,
        op: "fixed".into(),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum InputCase {
    Regular,
    NoOrigin,
    Extended,
}

struct Pair {
    tokens: Vec<NodeId>,
    pos: NodeId,
    copy: CopyRead,
    reuse: Reuse,
}

#[derive(PartialEq, Debug)]
struct Observation {
    reading: CopyReading,
    copy: Vec<u64>,
    winners: Vec<(u32, Option<NodeId>, usize)>,
    reuse: Vec<u64>,
}

impl Pair {
    fn new(first: u32, last: u32, pad: usize, case: InputCase) -> (Self, Graph) {
        let first = if case == InputCase::Extended {
            WIDTH as u32
        } else {
            first
        };
        let ids = [0, 1, first, END, 0, 1, last, 0, 1];
        let mut g = Graph::new(&[], vec![], vec![], END as _, true, Predict::Final);
        g.set_state_budgets(StateBudgets {
            max_nodes: 128,
            max_edges: 64,
            max_dense_values: 128,
        });
        let addr = g.declare_dense("copy.address", 1).unwrap();
        let mut tokens = vec![];
        for id in ids {
            g.add(id.into());
            let n = g.current().unwrap();
            if case != InputCase::NoOrigin || tokens.len() != 2 {
                g.set_provenance(n, origin(Mode::Observed)).unwrap();
            }
            g.set_dense(n, addr, &[0.]).unwrap();
            crate::cycle::write_sequence(&mut g, n, tokens.last().copied(), None).unwrap();
            for _ in 0..pad {
                g.add_node(NodeKind::Goal, origin(Mode::Observed)).unwrap();
            }
            let lexical = if id == END {
                LexicalIdentity::end()
            } else {
                LexicalIdentity::word(&id.to_string())
            };
            write_occurrence(&mut g, n, &lexical, FormLimits::for_document(ids.len(), 16)).unwrap();
            tokens.push(n);
        }
        let pos = g.add_node(NodeKind::Goal, origin(Mode::Observed)).unwrap();
        let row = g.declare_dense("prediction/below", WIDTH).unwrap();
        g.set_dense(pos, row, &base()).unwrap();
        let mut reuse = runs(2);
        reuse.paths[0].weight = 1.;
        let copy = supplied_copy();
        let mut demand = copy.occurrences().unwrap();
        if case != InputCase::Extended {
            demand.input_width = WIDTH;
        }
        assert!(g.prepare_runs(crate::lexical::FORM, demand).unwrap());
        (
            Self {
                tokens,
                pos,
                copy,
                reuse,
            },
            g,
        )
    }

    fn measure(&self, g: &mut Graph) -> Observation {
        let mut demand = self.copy.occurrences().unwrap();
        demand.input_width = WIDTH;
        g.prepare_runs(crate::lexical::FORM, demand).unwrap();
        assert!(!g.prepare_runs(crate::lexical::FORM, demand).unwrap());
        let rev = g.mutation_revision();
        let reading = self.copy.reading(g, self.pos).unwrap().unwrap();
        let c = self
            .copy
            .apply(g, self.pos, self.tokens[8], &base())
            .unwrap();
        let found = self.reuse.read(g, &base()).unwrap();
        let winners = found
            .candidates
            .iter()
            .map(|c| (c.word, c.run.witness, c.run.length))
            .collect();
        let reuse = bits(&self.reuse.predict(g, &base()).unwrap());
        assert_eq!(g.mutation_revision(), rev);
        Observation {
            reading,
            copy: bits(&c.row),
            winners,
            reuse,
        }
    }
}

fn layouts() -> impl Iterator<Item = (bool, u32, u32, usize)> {
    [false, true].into_iter().flat_map(|reverse| {
        let (a, b) = if reverse { (3, 2) } else { (2, 3) };
        [a, b]
            .into_iter()
            .flat_map(move |last| [0, 2].into_iter().map(move |pad| (reverse, a, last, pad)))
    })
}

#[test]
fn retirement_policy_witnesses() {
    let mut count = 0;
    for (reverse, a, last, pad) in layouts() {
        let (p, mut g) = Pair::new(a, last, pad, InputCase::Regular);
        let original = p.measure(&mut g);
        let rd = &original.reading;
        assert_eq!(rd.places, vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(rd.features[3], rd.weights[0] + rd.weights[4]);
        assert_eq!(
            rd.copy.iter().find(|x| x.0 == a).unwrap().1,
            rd.weights[0] + if a == last { rd.weights[4] } else { 0. }
        );
        assert!(original.winners.contains(&(last, Some(p.tokens[6]), 2)));
        assert_eq!(
            original.winners.contains(&(a, Some(p.tokens[2]), 2)),
            a != last
        );
        g.set_provenance(p.pos, origin(Mode::Statistical)).unwrap();
        assert_eq!(p.measure(&mut g), original);
        g.set_provenance(p.pos, origin(Mode::Observed)).unwrap();
        for i in [2, 6] {
            g.set_provenance(p.tokens[i], origin(Mode::Statistical))
                .unwrap();
            let arm = p.measure(&mut g);
            assert_eq!(
                arm.reading.places,
                rd.places
                    .iter()
                    .copied()
                    .filter(|j| j + 1 != i)
                    .collect::<Vec<_>>()
            );
            assert_ne!(arm.copy, original.copy);
            assert_eq!(arm.winners, original.winners);
            assert_eq!(arm.reuse, original.reuse);
            g.set_provenance(p.tokens[i], origin(Mode::Observed))
                .unwrap();
            assert_eq!(p.measure(&mut g), original);
            println!(
                "O {reverse} {last} {pad} {i} {:?} {:?} {:?} {:?}",
                original.copy, arm.copy, arm.winners, arm.reuse
            );
            count += 1;
        }
    }
    assert_eq!(count, 16);
    println!("TOTAL witnesses {count}");
}

#[test]
fn retirement_policy_boundaries() {
    let mut count = 0;
    for (_, a, last, pad) in layouts() {
        let (p, mut g) = Pair::new(a, last, pad, InputCase::Regular);
        let original = p.measure(&mut g);
        let rd = &original.reading;
        assert!(rd.copy.contains(&(END, rd.weights[1])));
        assert!(!original.winners.iter().any(|x| x.0 == END));
        for i in [0, 2, 4, 6] {
            let mut arm = g.clone();
            link_form(&mut arm, p.tokens[i], false).unwrap();
            let x = p.measure(&mut arm);
            assert_eq!(x.reading.copy, rd.copy);
            assert_eq!(x.reading.weights, rd.weights);
            assert_eq!(x.reading.places, rd.places);
            let prefix = i == 0 || i == 4;
            if prefix {
                assert_eq!(x.reading.features[3], rd.weights[0]);
            } else {
                assert_eq!(x.reading.features[3], rd.features[3]);
                assert!(!x.winners.iter().any(|w| w.1 == Some(p.tokens[i])));
            }
            assert_eq!(original.copy != x.copy, prefix);
            assert_eq!(original.reuse != x.reuse, !prefix && a != last);
            link_form(&mut arm, p.tokens[i], true).unwrap();
            assert_eq!(p.measure(&mut arm), original);
            println!("O detached {a} {last} {pad} {i} copy_changed={} reuse_changed={} witness_changed={} {:?} {:?}",original.copy!=x.copy,original.reuse!=x.reuse,original.winners!=x.winners,x.winners,x.reuse);
            count += 1;
        }
        let (p, mut g) = Pair::new(a, last, pad, InputCase::NoOrigin);
        let rev = g.mutation_revision();
        let e = p.copy.reading(&g, p.pos).unwrap_err();
        assert!(e.contains("no origin"));
        let before = bits(&p.reuse.predict(&g, &base()).unwrap());
        assert_eq!(rev, g.mutation_revision());
        g.set_provenance(p.tokens[2], origin(Mode::Observed))
            .unwrap();
        assert_eq!(before, bits(&p.reuse.predict(&g, &base()).unwrap()));
        assert!(p.copy.reading(&g, p.pos).unwrap().is_some());
        println!("O origin {a} {last} {pad} {e} {before:?}");
        let (p, g) = Pair::new(a, last, pad, InputCase::Extended);
        let rev = g.mutation_revision();
        let actual = p.copy.reading(&g, p.pos).unwrap().unwrap();
        assert!(actual.copy.contains(&(WIDTH as u32, actual.weights[0])));
        let err = p.reuse.read(&g, &base()).err().unwrap();
        assert!(matches!(
            err,
            ReadError::Invalid("token outside the vocabulary")
        ));
        assert_eq!(rev, g.mutation_revision());
        println!("O extended {a} {last} {pad} {:?} {err:?}", actual.copy);
    }
    assert_eq!(count, 32);
    println!("TOTAL boundary {count}");
}
