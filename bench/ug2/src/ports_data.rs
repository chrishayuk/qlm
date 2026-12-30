//! Anonymous observation fixture, separate from induction. All positions are
//! mutable. The final answer symbol is always supplied by ordinary feedback.
use crate::data::*;
#[derive(Clone)]
pub struct Case {
    pub trial: Trial,
    pub pivot: usize,
    pub replacement: Option<usize>,
}
pub struct Design {
    query: [usize; 3],
    dir: [isize; 2],
    adj: isize,
    output: isize,
}
impl Design {
    fn new(s: u64) -> Self {
        let mut r = Rng(s ^ (246 << 40));
        let mut query = [0, 1, 2];
        r.perm(&mut query);
        let mut sign = || if r.pick(2) == 0 { -1 } else { 1 };
        Self {
            query,
            dir: [sign(), sign()],
            adj: sign(),
            output: sign(),
        }
    }
}
fn find(v: &[u32], start: usize, k: u32, dir: isize) -> Option<usize> {
    (1..v.len())
        .map_while(|i| start.checked_add_signed(dir * i as isize))
        .find(|&j| v.get(j) == Some(&k))
}
pub fn make(s: u64, law: &str, n: usize, kind: &str, salt: u64) -> Vec<Case> {
    let design = Design::new(s);
    let mut r = Rng(s ^ (salt << 40));
    let mut draws = Rng(s ^ (salt << 40) ^ 0x201004);
    let mut used = std::collections::BTreeSet::new();
    let mut fresh = || loop {
        let x = draws.pick(1_000_000_000) as u32 + 1;
        if used.insert(x) {
            break x;
        }
    };
    let derived = law == "derived";
    let h = match law {
        "same" => 0,
        "dual" => 1,
        "triple" | "derived" => 2,
        _ => panic!(),
    };
    (0..n)
        .map(|_| {
            let key = [fresh(), fresh(), fresh(), fresh()];
            let target = if h == 0 {
                key[0]
            } else if h == 1 {
                key[1]
            } else if derived {
                key[3]
            } else {
                key[2]
            };
            let mut records = vec![];
            let c = if derived { 3 } else { 2 };
            for side in 0..2 {
                let mut band = vec![1, c, 1, c];
                for _ in 0..r.pick(if kind == "long" { 6 } else { 3 }) {
                    band.push(if r.pick(2) == 0 { 1 } else { c })
                }
                r.perm(&mut band);
                if side == 0 {
                    band.insert(0, c)
                } else {
                    band.push(c)
                }
                if derived {
                    for _ in 0..1 + r.pick(2) {
                        if side == 0 {
                            band.push(c)
                        } else {
                            band.insert(0, c)
                        }
                    }
                }
                records.extend(band);
                if side == 0 {
                    records.push(0)
                }
            }
            let mut text = vec![];
            let mut first = 0;
            for id in records {
                let gap = if kind == "long" {
                    2 + r.pick(4)
                } else {
                    r.pick(3)
                };
                text.extend((0..gap).map(|_| fresh()));
                let j = text.len() + 1;
                text.extend([fresh(), key[id], fresh()]);
                if id == 0 {
                    first = j;
                    if derived {
                        text[j.checked_add_signed(design.adj).unwrap()] = key[3]
                    }
                }
            }
            let mut pivot = first;
            for u in 0..h {
                let k = if u == 0 { key[1] } else { key[c] };
                pivot = find(&text, pivot, k, design.dir[u]).unwrap();
            }
            let shift = design.output;
            let referent = pivot.checked_add_signed(shift).unwrap();
            if kind == "prior" {
                for (i, x) in text.iter_mut().enumerate() {
                    if i != pivot
                        && *x == target
                        && !(derived && i == first.checked_add_signed(design.adj).unwrap())
                    {
                        *x = fresh()
                    }
                }
            }
            if kind == "tied" {
                let label = text[referent];
                for (i, x) in text.iter_mut().enumerate() {
                    if i != referent && !key.contains(x) && r.pick(3) == 0 {
                        *x = label
                    }
                }
            }
            text.extend((0..1 + r.pick(4)).map(|_| fresh()));
            text.extend(design.query.map(|j| key[j]));
            let prev = if h == 0 {
                None
            } else {
                let from = if h == 1 {
                    first
                } else {
                    find(&text, first, key[1], design.dir[0]).unwrap()
                };
                let mut changed = text.clone();
                changed[pivot] = u32::MAX;
                find(&changed, from, target, design.dir[h - 1])
                    .and_then(|j| j.checked_add_signed(shift))
                    .filter(|&j| j < text.len())
            };
            Case {
                pivot,
                replacement: prev,
                trial: Trial {
                    goal: text[referent],
                    text,
                    referent,
                    trail: vec![],
                    other: 0,
                    revoke: 0,
                    sham: 0,
                },
            }
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixture_consistency() {
        for seed in 9800..9810 {
            let d = Design::new(seed);
            for law in ["same", "dual", "triple", "derived"] {
                for kind in ["prior", "long", "train"] {
                    for x in make(seed, law, 24, kind, 1100 + u64::from(kind != "prior")) {
                        let t = x.trial.text;
                        let q = |j| t.len() - 3 + d.query.iter().position(|&k| k == j).unwrap();
                        let a = find(&t, q(0), t[q(0)], -1).unwrap();
                        let b = find(&t, a, t[q(1)], d.dir[0]);
                        let target = match law {
                            "same" => a,
                            "dual" => b.unwrap(),
                            "triple" => find(&t, b.unwrap(), t[q(2)], d.dir[1]).unwrap(),
                            "derived" => find(
                                &t,
                                b.unwrap(),
                                t[a.checked_add_signed(d.adj).unwrap()],
                                d.dir[1],
                            )
                            .unwrap(),
                            _ => panic!(),
                        };
                        assert_eq!(target, x.pivot, "{seed} {law} {kind}");
                        assert_eq!(target.checked_add_signed(d.output), Some(x.trial.referent));
                    }
                }
            }
        }
    }
}
