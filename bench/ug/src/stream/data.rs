//! The hidden simulator moves entire containers. The queried object has no
//! influence on creation or scheduling of events.
use super::*;
#[derive(Clone)]
pub(super) struct Trial {
    pub input: Case,
    pub states: Vec<usize>,
    pub slots: Vec<usize>,
    pub order: Vec<usize>,
}
pub(super) fn simulate(
    rows: &[Vec<u32>],
    order: &[usize],
    family: &str,
    rev: bool,
    sub: Option<(usize, usize, usize)>,
) -> Trial {
    let mut places = BTreeMap::<u32, Vec<u32>>::new();
    for &v in rows.iter().flatten() {
        places.entry(v).or_insert_with(|| vec![v]);
    }
    let query = rows[0][0];
    let mut states = vec![0];
    let mut slots = vec![];
    let mut times = (0..rows.len() - 1).collect::<Vec<_>>();
    if rev {
        times.reverse()
    }
    for t in times {
        let mut fields = order.to_vec();
        if let Some((time, from, to)) = sub {
            if time == t {
                for x in &mut fields {
                    if *x == from {
                        *x = to
                    }
                }
            }
        }
        let r = &rows[t + 1];
        let labels = fields.iter().map(|&i| r[i]).collect::<Vec<_>>();
        let [a, b, c, d, e] = labels[..] else {
            panic!()
        };
        let old = *places.iter().find(|(_, v)| v.contains(&query)).unwrap().0;
        match family {
            "merge" => {
                if a != b {
                    let moved = places.insert(a, vec![]).unwrap();
                    places.get_mut(&b).unwrap().extend(moved)
                }
            }
            "exchange" | "masked" => {
                if family != "masked" || d != e {
                    let first = places.remove(&a).unwrap();
                    let second = places.insert(b, first).unwrap();
                    places.insert(a, second);
                }
            }
            "cycle" => {
                let first = places.remove(&a).unwrap();
                let second = places.insert(b, first).unwrap();
                let third = places.insert(c, second).unwrap();
                places.insert(a, third);
            }
            _ => panic!(),
        }
        let next = *places.iter().find(|(_, v)| v.contains(&query)).unwrap().0;
        let last = *states.last().unwrap();
        let j = if old == next {
            last
        } else {
            let field = fields[labels.iter().position(|&x| x == next).unwrap()];
            1 + 5 * t + field
        };
        states.push(j);
        slots.push(t);
    }
    let gold = *states.last().unwrap();
    assert_eq!(
        rows.iter().flatten().nth(gold).unwrap(),
        places.iter().find(|(_, v)| v.contains(&query)).unwrap().0
    );
    Trial {
        input: Case {
            rows: rows.to_vec(),
            gold,
            via: vec![],
        },
        states,
        slots,
        order: order.to_vec(),
    }
}
pub(super) fn make(spec: &Config, n: usize, h: usize, w: usize, part: u64) -> Vec<Trial> {
    let mut g = Rng(spec.seed ^ 0x83841);
    let mut order = (0..5).collect::<Vec<_>>();
    g.shuffle(&mut order);
    let mut g = Rng(spec.seed ^ part);
    (0..n)
        .map(|_| {
            let mut ids = BTreeSet::new();
            while ids.len() < w {
                ids.insert(1 + g.pick(1_000_000_000) as u32);
            }
            let mut v = ids.into_iter().collect::<Vec<_>>();
            let mut rows = vec![vec![v[g.pick(w)]]];
            for _ in 0..h {
                g.shuffle(&mut v);
                let mut r = v[..5].to_vec();
                if g.pick(2) == 0 {
                    r[order[4]] = r[order[3]]
                }
                rows.push(r);
            }
            simulate(&rows, &order, &spec.family, spec.seed % 2 == 1, None)
        })
        .collect()
}
