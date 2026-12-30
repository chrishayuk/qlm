use crate::{
    course::*,
    fault::{project, scene},
    graph::*,
    join::*,
    scale::alphabet,
    splice::*,
    Rng,
};
// Independent flat enumeration with every boundary, including empty edits.
fn direct_count(b: &Batch, ops: &[E], d: usize) -> (u64, u64) {
    let k = ops.len();
    let mut count = 0;
    let mut n = 0;
    for key in 0..k.pow(d as u32) {
        let mut z = key;
        let word = (0..d)
            .map(|_| {
                let a = z % k;
                z /= k;
                a
            })
            .collect::<Vec<_>>();
        for (j, &id) in word.iter().enumerate() {
            let w = flat(&ops[id]);
            let l = word[..j]
                .iter()
                .flat_map(|&a| flat(&ops[a]))
                .collect::<Vec<_>>();
            let r = word[j + 1..]
                .iter()
                .flat_map(|&a| flat(&ops[a]))
                .collect::<Vec<_>>();
            for a in 0..=w.len() {
                for h in a..=w.len() {
                    for fill in ops.iter().map(Some).chain([None]) {
                        let mut t = l.clone();
                        t.extend(&w[..a]);
                        if let Some(op) = fill {
                            t.extend(flat(op))
                        }
                        t.extend(&w[h..]);
                        t.extend(&r);
                        n += 1;
                        if b.q.iter().zip(&b.y).all(|(&q, &y)| {
                            b.values[t.iter().fold(q, |p, &o| b.maps[o][p] as usize)] == y
                        }) {
                            count += 1
                        }
                    }
                }
            }
        }
    }
    (count, n)
}
#[test]
fn interval_counts_and_replay() {
    let atoms = alphabet(3);
    let mut ops = atoms.clone();
    ops.push(chain(&atoms, &[2, 1, 2]));
    ops.push(chain(&atoms, &[2, 1, 0]));
    let mut r = Rng(11171);
    let mut mirrored = false;
    for example in 0..48 {
        let w = if example == 0 {
            vec![1, 1, 2, 1, 1]
        } else {
            (0..(1 + r.pick(7))).map(|_| r.pick(3)).collect()
        };
        let e = chain(&atoms, &w);
        let cases = (0..5)
            .map(|_| project(scene(&mut r, 3, 9, 0, 0), &e))
            .collect::<Vec<_>>();
        let b = Batch::new(cases.iter().map(|x| &x.obs));
        let f = search(&b, &ops, 3, 200000, 1000);
        let mut total = 0;
        for d in 1..=f.depth {
            let (n, v) = direct_count(&b, &ops, d);
            total += v;
            assert_eq!(if d == f.depth { f.hits } else { 0 }, n)
        }
        assert_eq!(total, f.checked);
        if let Some(p) = f.program {
            mirrored |= p.left.len() > p.right.len();
            let c = p.code(&ops, true);
            if c.is_empty() {
                assert!(b.q.iter().zip(&b.y).all(|(&q, &y)| b.values[q] == y))
            } else {
                assert_eq!(evaluate(&cases, &chain(&atoms, &c)).refs, 5)
            }
        }
    }
    assert!(mirrored)
}
#[test]
fn interval_refuses_bad_domains_and_bounds() {
    let ops = alphabet(2);
    let mut row = project(scene(&mut Rng(9), 2, 7, 0, 0), &ops[1]);
    let reason = |o: &Observation, cap, width| search(&Batch::new([o]), &ops, 4, cap, width).halt;
    assert_eq!(reason(&row.obs, 0, 99), "postings");
    assert_eq!(reason(&row.obs, 1000, 0), "width");
    row.obs.graph.arcs[0][0] = 0;
    assert_eq!(reason(&row.obs, 1000, 99), "nonunique");
    row.obs.graph.arcs[0] = row.obs.graph.arcs[1].clone();
    row.obs.graph.values.fill(1);
    row.obs.answer = 1;
    assert_eq!(reason(&row.obs, 1000, 99), "nonunique");
}
