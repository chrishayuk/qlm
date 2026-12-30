use crate::{graph::*, join, library::*, loops::*, repair, search::*, world::*};
fn limits() -> Limits {
    Limits {
        repeat: 12,
        width: 6,
        depth: 10,
    }
}
#[test]
fn contract_and_cold_equivalence() {
    let mut g = Rng(10270);
    for steps in [&[1, -2, 2][..], &[-1, 1, 2, 2], &[2, 1, -2, 1, 2, -1]] {
        for dense in [false, true] {
            let cases = (0..8)
                .map(|_| {
                    if dense {
                        lattice(&mut g, steps, 4, 2, false)
                    } else {
                        chain(&mut g, steps, 4, 2, false)
                    }
                })
                .collect::<Vec<_>>();
            let mut s = String::new();
            for d in steps {
                s.push('E');
                s.push_str(match d {
                    1 => "R",
                    2 => "RR",
                    -1 => "L",
                    -2 => "LL",
                    _ => unreachable!(),
                })
            }
            let score = score(&cases, &s, 12);
            assert_eq!(score.exact_trace, 8);
            assert_eq!(score.refs, 8);
            let rev = cases.into_iter().map(reverse_case).collect::<Vec<_>>();
            assert_eq!(
                crate::search::score(&rev, &s.replace('E', "A"), 12).exact_trace,
                8
            );
        }
    }
}
#[test]
fn pair_is_a_relaxation() {
    let mut g = Rng(11);
    let lim = limits();
    for n in 2..8 {
        let x = (0..n)
            .map(|_| chain(&mut g, &[1, 1, -1], 4, 2, false))
            .collect::<Vec<_>>();
        let (v, q) = pack(&x);
        let mut f = Fit::default();
        let tables = crate::pair::tables(&v, &q, 12, "pair", 91, &mut f);
        let mut p = Plan::default();
        let s = "EREREL";
        p.path(s);
        p.run(v, 12, |_, sess| {
            for i in 1..=s.len() {
                let a = sess.value(0, p.names[&s[..i]]).unwrap().map();
                let state = q.iter().map(|&(x, _)| a[x] as usize).collect::<Vec<_>>();
                for t in &tables {
                    assert!(t.cost(&state) <= (s.len() - i) as i64)
                }
            }
        });
        let individual = fit(&x, lim, "independent", 42, &Bank::default());
        assert!(individual.prep > 0);
    }
}
#[test]
fn loop_limit_and_restoration() {
    let mut g = Rng(44);
    let sh = Shape {
        delta: 2,
        earlier: false,
        variable: false,
        collision: true,
        versions: 3,
        distract: 5,
    };
    let f = (0..8).map(|_| fork(&mut g, 6, sh)).collect::<Vec<_>>();
    let x = f.iter().map(|a| a.case.clone()).collect::<Vec<_>>();
    assert_eq!(score(&x, "E2RR*", 5).defined, 0);
    let a = audit(&f, "E2RR*", 6);
    assert_eq!(
        (a.restored, a.redirected, a.removed_to_query, a.sham),
        (24, 8, 8, 8)
    );
}
#[test]
fn observed_distinct_use_and_disambiguation() {
    let mut g = Rng(61);
    let t = (0..10)
        .map(|_| chain(&mut g, &[1, 2], 4, 1, false))
        .collect::<Vec<_>>();
    let u = (0..10)
        .map(|_| chain(&mut g, &[1, 2], 4, 2, false))
        .collect::<Vec<_>>();
    let r = repair::repair(
        &t,
        &u,
        "ARARR",
        repair::Policy {
            mode: "guided",
            rounds: 4,
            budget: 90,
            repeat: 12,
            seed: 81,
            parity: 8,
            total: 180,
        },
    );
    assert_eq!(r.restored, r.probed);
    assert_eq!(r.checks, 8);
    assert_eq!(r.replay_loss + r.new_loss, 0);
}
#[test]
fn join_enumerates_shortest_witness() {
    let mut rng = Rng(228);
    let b = Bank {
        pieces: vec!["EL".into(), "ER".into()],
        exclusive: true,
    };
    let x = (0..12)
        .map(|_| lattice(&mut rng, &[1, -1, 1], 4, 2, false))
        .collect::<Vec<_>>();
    let f = join::join(&x, limits(), &b, 64, 500);
    assert_eq!(f.examined, 14);
    assert_eq!(score_lib(&x, &f.winner, 12, &b).exact_trace, 12);
}
