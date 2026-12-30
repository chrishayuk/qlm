//! Independent small-case checks of execution, sharing and late binding.
use crate::{
    cover::{self, Test},
    egraph::*,
    fault::{project, scene},
    graph::*,
    join::{self, chain},
    matrix,
    orbit::{self, Loop},
    readout, relation, remap,
    scale::alphabet,
    Rng,
};
use std::collections::BTreeMap;
#[test]
#[should_panic]
fn reject_outside_world() {
    let mut g = scene(&mut Rng(1), 3, 5, 0, 0);
    g.arcs[1][0] = 6;
    let o = Observation {
        graph: g,
        answer: 1,
    };
    let _ = Batch::new([&o]);
}
#[test]
fn occurrence_not_value() {
    let g = Scene {
        values: vec![42, 42, 8],
        root: 0,
        arcs: vec![vec![2, 3, 0], vec![0, 1, 2]],
    };
    let c = project(g, &E::At(0));
    let a = evaluate(std::slice::from_ref(&c), &E::At(0).link(&E::At(1), false));
    assert_eq!((a.hits, a.refs, a.picks), (1, 0, vec![1]));
    let b = evaluate(&[c], &E::At(1).link(&E::At(0), true));
    assert_eq!(b.refs, 1)
}
#[test]
fn composition_count_vs_full_grammar() {
    let mut r = Rng(121212);
    for _ in 0..60 {
        let ops = alphabet(3);
        let w: Vec<_> = (0..4).map(|_| r.pick(3)).collect();
        let e = chain(&ops, &w);
        let cases = (0..6)
            .map(|_| project(scene(&mut r, 3, 7, 3, 16), &e))
            .collect::<Vec<_>>();
        let b = Batch::new(cases.iter().map(|x| &x.obs));
        let mut matches = 0;
        for d in 1..=4 {
            for key in 0..3u32.pow(d) {
                let v = (0..d)
                    .map(|i| (key / 3u32.pow(i) % 3) as usize)
                    .collect::<Vec<_>>();
                let c = chain(&ops, &v);
                if cases.iter().all(|x| {
                    let g = &x.obs.graph;
                    let j = crate::fault::target(&c, g, g.root as u32 + 1);
                    if j == 0 {
                        x.obs.answer == 0
                    } else {
                        g.values[j as usize - 1] == x.obs.answer
                    }
                }) {
                    matches += 1
                }
            }
            if matches > 0 {
                for fast in [true, false] {
                    let fit = join::learn(
                        &b,
                        &ops,
                        join::Limit {
                            depth: 4,
                            fast,
                            states: 500,
                            links: 500,
                            pages: 2000,
                            checks: 50000,
                        },
                    );
                    assert_eq!(fit.log.last().unwrap().matches, matches);
                    assert_eq!(fit.first.len(), d as usize);
                    assert_eq!(evaluate(&cases, &chain(&ops, &fit.last)).hits, cases.len())
                }
                break;
            }
        }
        assert!(matches > 0)
    }
}
#[test]
fn join_never_claims_unfinished_layer() {
    let c = project(scene(&mut Rng(910), 3, 6, 0, 0), &E::At(0));
    let b = Batch::new([&c.obs]);
    let mut lim = join::Limit {
        depth: 4,
        fast: false,
        states: 500,
        links: 500,
        pages: 2000,
        checks: 1,
    };
    for reason in ["checks", "index", "links"] {
        let f = join::learn(&b, &alphabet(3), lim);
        assert_eq!(f.halt, reason);
        assert!(f.solution.is_none() && f.first.is_empty());
        lim.checks = 3000;
        lim.pages = 0;
        if reason == "index" {
            lim.links = 0
        }
    }
}
#[test]
fn incidence_equivalence() {
    let mut r = Rng(6721);
    let mut raw = vec![];
    for n in [6, 7, 29, 61, 94, 126] {
        let arcs = (0..4 * n)
            .map(|_| (r.pick(n), r.pick(n)))
            .collect::<Vec<_>>();
        raw.push(relation::Raw {
            root: r.pick(n),
            values: vec![1; n],
            arcs,
        })
    }
    let inputs = raw
        .iter()
        .map(|g| Observation {
            graph: relation::materialize(g, &relation::menu(0)[..10]),
            answer: 1,
        })
        .collect::<Vec<_>>();
    let b = Batch::new(&inputs);
    let (maps, _) = matrix::derive(&raw, &matrix::bases());
    assert_eq!(&maps[..6], &b.maps[..6]);
    let choices = relation::menu(0)
        .into_iter()
        .filter(|op| {
            matches!(
                op,
                relation::Lens::Unique(0..=5) | relation::Lens::Meet(_, 0..=5)
            )
        })
        .collect::<Vec<_>>();
    let data = raw
        .iter()
        .map(|g| Observation {
            graph: relation::materialize(g, &choices),
            answer: 1,
        })
        .collect::<Vec<_>>();
    assert_eq!(Batch::new(&data).maps, maps);
    assert!(matrix::calc("rel_flip", &vec![0], None).is_err())
}
#[test]
fn loops_stop_or_wait() {
    let mut r = Rng(5454);
    for n in 1..48 {
        let mut f = vec![0u32];
        let mut g = vec![0u32];
        for _ in 0..n {
            f.push(r.pick(n + 1) as u32);
            g.push(r.pick(2) as u32)
        }
        for positive in [false, true] {
            let map = orbit::execute(&f, &g, positive).unwrap();
            for (i, &j) in map.iter().enumerate() {
                let mut a = i;
                let mut out = 0;
                for _ in 0..n {
                    if a == 0 {
                        break;
                    }
                    if (g[a] != 0) == positive {
                        out = a as u32;
                        break;
                    }
                    a = f[a] as usize
                }
                assert_eq!(j, out)
            }
        }
    }
    assert!(orbit::execute(&vec![0, 9], &vec![0, 0], true).is_err())
}
fn template() -> Code {
    use Op::*;
    vec![
        Cond(Test::Is(vec![0], 7), vec![Move(1)], vec![Move(0)]),
        Iter(Loop {
            step: 1,
            positive: true,
            check: Test::Is(vec![], 9),
        }),
    ]
}
#[test]
fn late_binding_vs_complete_small_dictionary() {
    // Two unbound words plus explicit unresolved. Exercise cycles, a zero
    // return, and mappings which only become relevant after the first guard.
    let c = template();
    let mut rng = Rng(92512);
    let mut positive = 0;
    let mut negative = 0;
    for j in 0..32 {
        let mut cases = (0..4)
            .map(|_| project(scene(&mut rng, 2, 6, 3, 9), &E::At(0)))
            .collect::<Vec<_>>();
        let mut b = Batch::new(cases.iter().map(|x| &x.obs));
        if j % 2 == 0 {
            let v = remap::Binding {
                source: 0,
                axes: vec![1, 0],
                words: BTreeMap::from([(7, 1), (9, 2)]),
            };
            let deployed = execute(&mut b, &v.apply(&c), &[]);
            for (i, &q) in b.q.iter().enumerate() {
                cases[i].obs.answer = b.values[deployed.root[q] as usize]
            }
            b = Batch::new(cases.iter().map(|x| &x.obs))
        }
        let mut exists = false;
        for axes in [vec![0, 1], vec![1, 0]] {
            for x in 0..=3 {
                for y in 0..=3 {
                    if x == y && x > 0 {
                        continue;
                    }
                    let mut words = BTreeMap::new();
                    if x != 0 {
                        words.insert(7, x);
                    }
                    if y != 0 {
                        words.insert(9, y);
                    }
                    let v = remap::Binding {
                        source: 0,
                        axes: axes.clone(),
                        words,
                    };
                    let deployed = execute(&mut b, &v.apply(&c), &[]);
                    exists |= b.loss(&deployed.root) == 0;
                    for (i, &q) in b.q.iter().enumerate() {
                        assert_eq!(remap::scalar(&b, i, &v, &c).0, deployed.root[q])
                    }
                }
            }
        }
        let f = remap::solve(&b, std::slice::from_ref(&c), "blind", 139, 512);
        assert!(!f.capped);
        assert_eq!(f.winner.is_some(), exists);
        if exists {
            positive += 1
        } else {
            negative += 1
        }
    }
    assert!(positive >= 16 && negative > 0)
}
#[test]
fn cover_runs_both_graph_branches() {
    let mut rng = Rng(1234);
    let rows = (0..96)
        .map(|i| {
            let mut g = scene(&mut rng, 2, 9, 4, 0);
            g.values[g.root] = 1 + i % 2;
            project(g, &E::At((i % 2) as usize))
        })
        .collect::<Vec<_>>();
    let b = Batch::new(rows.iter().map(|x| &x.obs));
    let l = cover::Limits {
        depth: 1,
        lexical: true,
        clauses: 4,
        reach: 12,
        guards: 48,
        gain: 1,
        support: 4,
        literals: 0,
        checks: 1000,
    };
    let a = cover::induce(&b, &[0, 1], l);
    let y = readout::verify(&rows, &a);
    assert_eq!(y.exact, 96);
    assert_eq!(a.rules.len(), 2)
}
#[test]
fn unrestricted_revision_replay() {
    let mut r = Rng(397);
    for _ in 0..8 {
        let rows = (0..36)
            .map(|_| {
                let g = scene(&mut r, 3, 11, 0, 35);
                let path = usize::from(g.arcs[2][g.root] == 0);
                let mut g = g;
                g.arcs[path][g.root] = 1 + r.pick(11) as u32;
                project(g, &E::At(path))
            })
            .collect::<Vec<_>>();
        let mut old = vec![];
        let mut replay = vec![];
        let limits = crate::frontier::Limit {
            depth: 2,
            probes: 1,
            width: 48,
            checks: 10000,
            conditions: 100,
            words: 12,
            min: 2,
        };
        for _ in 0..4 {
            let record = crate::frontier::revise(&rows, &mut old, &limits, true);
            assert!(record.before <= record.after);
            if let Some(h) = record.proposed {
                assert_eq!(record.before + h.gain, record.after);
                crate::frontier::enact(&mut replay, &h)
            }
            assert_eq!(
                serde_json::to_value(&old).unwrap(),
                serde_json::to_value(&replay).unwrap()
            );
        }
    }
}
