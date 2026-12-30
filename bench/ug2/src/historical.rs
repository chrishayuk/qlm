//! Additional evaluation for SHARE using sealed schedules. Included by sharing.rs.
use super::*;
pub fn history(m: Schedule) -> serde_json::Value {
    let s = &m.spec;
    let bound = s.lim.bound;
    let (p, id) = graph(m.code.as_ref(), bound);
    let mut order = (0..D).collect::<Vec<_>>();
    order.sort_by_key(|&j| {
        std::cmp::Reverse(m.flips.iter().filter(|&&v| v & (1 << j) != 0).count())
    });
    let mut panels = vec![];
    for kind in ["iid", "tied"] {
        let base = Arena::new(&s.world, 499 << 40, kind);
        let mut exact = vec![];
        let mut signs = vec![];
        let mut reports = vec![];
        let mut worlds = vec![];
        for version in 1..=4 {
            let mut a = base.clone();
            for (i, bit) in a.var.iter_mut().enumerate() {
                if *bit >= (1 << (3 * version)) {
                    a.obs[i] = 2_010_000_000 + i as u32;
                    a.alternate[i] = a.obs[i];
                    *bit = 0;
                }
            }
            let ctx = Context {
                p: &p,
                id,
                a: &a,
                bound,
                batch: s.batch,
            };
            let mut z = ctx.split(&order);
            let expanded = ctx.project(ALL);
            let gold = expanded.groups.iter().map(|e| e.2).collect::<Vec<_>>();
            for &j in &gold {
                if j != 0 {
                    assert_eq!(a.var[j - 1], 0)
                }
            }
            ctx.check(&mut z, &gold);
            assert_eq!((z.wrong, z.wrong_payload, z.coverage), (0, 0, TOTAL));
            let mut leaf = vec![usize::MAX; TOTAL];
            for (i, &(fixed, bits, reference, _)) in z.groups.iter().enumerate() {
                let free = ALL ^ fixed;
                let mut x = free;
                loop {
                    let w = (bits | x) as usize;
                    assert_eq!(leaf[w], usize::MAX);
                    assert_eq!(reference, gold[w]);
                    leaf[w] = i;
                    if x == 0 {
                        break;
                    }
                    x = (x - 1) & free;
                }
            }
            reports.push(
                json!({"version":version,"direct_us":expanded.us,"lanes":z.lanes,"us":z.us,
                "graph_calls":z.calls,"direct_calls":expanded.calls,"certificates":z.groups}),
            );
            exact.push(gold);
            let reps = leaf
                .iter()
                .map(|&i| z.groups[i].1 as usize)
                .collect::<Vec<_>>();
            signs.push(reps);
            worlds.push(a)
        }
        let mut collapse = vec![];
        for start in [0, 3] {
            for version in 0..4 {
                if start == version {
                    continue;
                }
                let mut wrong = 0;
                let mut wrong_payload = 0;
                let mut groups = std::collections::BTreeSet::new();
                for (h, &r) in signs[start].iter().enumerate() {
                    let got = exact[version][r];
                    let want = exact[version][h];
                    let val = |j: usize| {
                        if j == 0 {
                            0
                        } else {
                            worlds[version].obs[j - 1]
                        }
                    };
                    wrong += usize::from(got != want);
                    wrong_payload += usize::from(val(got) != val(want));
                    if got != want {
                        groups.insert(r);
                    }
                }
                collapse.push(json!({"start":start+1,"to":version+1,"wrong":wrong,
                    "wrong_payload":wrong_payload,"impure":groups.len(),"total":TOTAL}))
            }
        }
        let distinct = |table: &[Vec<usize>]| {
            (0..TOTAL)
                .map(|j| [table[0][j], table[1][j], table[2][j], table[3][j]])
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        };
        panels.push(json!({"kind":kind,"reads":reports,"collapse":collapse,
            "joint_groups":distinct(&signs),"answers":distinct(&exact)}))
    }
    json!({"seed":s.world,"panels":panels})
}
