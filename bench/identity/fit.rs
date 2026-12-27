use super::*;
#[path = "spelling.rs"]
mod spelling;
use qlm_block::{mix, select::backoff};
use serde_json::Value;
use std::path::Path;
const N: usize = 18;
type Weights = [f64; N];
type Gate = [Weights; 8];
const ALL: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const SOURCE: [&str; 3] = ["frankenstein", "moby_dick", "pride_and_prejudice"];
const TARGET: [&str; 4] = ["pg14668", "pg15659", "pg21", "pg6685"];
struct Event {
    p: Weights,
    group: usize,
    kind: usize,
    unseen: f64,
}
fn read(base: &Path, name: &str, mode: &str) -> Vec<Event> {
    let s = fs::read_to_string(base.join(format!("{name}.{mode}"))).unwrap();
    let rows = s
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let (t, _, _, kind, group, unseen, p, _, _, _): (
                usize,
                String,
                u32,
                usize,
                usize,
                f64,
                Weights,
                usize,
                usize,
                u64,
            ) = serde_json::from_str(line).unwrap();
            assert_eq!(t, START + i);
            assert!(
                group < 8 && kind < 3 && p[0] > 0. && p.iter().all(|&x| (0.0..=1.).contains(&x))
            );
            if kind == 0 {
                assert!(p[1..].iter().all(|&x| x == 0.));
            }
            Event {
                group,
                kind,
                p,
                unseen,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 3072);
    rows
}
fn source(b: &Path) -> Vec<Event> {
    SOURCE
        .into_iter()
        .flat_map(|n| read(b, n, "full"))
        .collect()
}
fn dot(p: &Weights, w: &Weights) -> f64 {
    p.iter().zip(w).map(|(a, b)| a * b).sum()
}
fn terminal(p: &Weights, w: &Weights) -> f64 {
    let mut lp = vec![p[0].ln(), (-p[0]).ln_1p()];
    let mut z = w[0];
    for (&p, &weight) in p.iter().zip(w).skip(1) {
        if weight > 0. {
            z += weight;
            lp = mix::linear(&lp, &[p, 1. - p], weight / z, f64::MIN_POSITIVE).unwrap();
        }
    }
    let q = lp[0].exp();
    assert!(
        (z - 1.).abs() < 1e-10
            && (q / dot(p, w) - 1.).abs() < 1e-9
            && (q + lp[1].exp() - 1.).abs() < 1e-10
    );
    q
}
fn initial(idx: &[usize]) -> Weights {
    let mut w = [0.; N];
    for &i in idx {
        w[i] = 1. / idx.len() as f64
    }
    w
}
// Fractional evidence, with Dirichlet pseudo-counts centered on the prior.
fn update(data: &[Event], prior: Weights, strength: f64, group: Option<usize>) -> Weights {
    let mut w = prior;
    for _ in 0..30 {
        let mut total = 0.;
        let mut hits = [0.; N];
        for r in data.iter().filter(|r| group.is_none_or(|g| r.group == g)) {
            let z = dot(&r.p, &w);
            for i in 0..N {
                hits[i] += w[i] * r.p[i] / z;
            }
            total += 1.;
        }
        for i in 0..N {
            w[i] = backoff(hits[i], total, strength, prior[i]);
        }
    }
    w
}
fn fit(data: &[Event], idx: &[usize], context: bool, prior: Option<&Gate>) -> Gate {
    let global = update(data, initial(idx), 2., None);
    std::array::from_fn(|g| match prior {
        Some(pr) => update(data, pr[g], 64., Some(g)),
        None if context => update(data, global, 48., Some(g)),
        None => global,
    })
}
fn score(g: &Gate, rows: &[Event]) -> Value {
    let mut loss = [0.; 3];
    let mut n = [0usize; 3];
    let mut bins = [[0.; 3]; 10];
    let mut blocks = vec![0.; rows.len().div_ceil(128)];
    let mut brier = 0.;
    let mut binary = 0.;
    let mut predicted = 0.;
    for (i, r) in rows.iter().enumerate() {
        let w = &g[r.group];
        let l = -terminal(&r.p, w).log2();
        loss[r.kind] += l;
        n[r.kind] += 1;
        blocks[i / 128] += l;
        let new = w[0] * r.unseen;
        let truth = f64::from(r.kind == 0);
        predicted += new;
        brier += (new - truth).powi(2);
        binary -= if r.kind == 0 { new } else { 1. - new }.log2();
        let b = &mut bins[(10. * new).floor() as usize];
        b[0] += 1.;
        b[1] += new;
        b[2] += truth;
    }
    let total = rows.len() as f64;
    json!({"bits":loss.iter().sum::<f64>()/total,"sum":loss,"n":n,"brier":brier/total,"binary":binary/total,"forecast":predicted/total,"bins":bins,"blocks":blocks})
}
fn choose(src: &[Event], gate: &Gate) -> [usize; 8] {
    // Evaluate one-read policies under frozen fitted weights. Forgone reads yield the long-memory row.
    std::array::from_fn(|group| {
        let w = &gate[group];
        let mut gain = [0.; 8];
        for r in src.iter().filter(|r| r.group == group) {
            let mut p = r.p;
            p[10..].fill(r.p[3]);
            let base = dot(&p, w);
            for i in 0..8 {
                let delta = w[i + 10] * (r.p[i + 10] - r.p[3]);
                gain[i] += ((base + delta) / base).log2() - 0.002;
            }
        }
        let mut best = 8;
        for i in 0..8 {
            if gain[i] > 0. && (best == 8 || gain[i] > gain[best]) {
                best = i;
            }
        }
        best
    })
}
pub(super) fn schedule(b: &Path) -> [usize; 8] {
    let src = source(b);
    choose(&src, &fit(&src, ALL, true, None))
}
pub(super) fn evaluate(b: &Path, dev: bool) {
    let src = source(b);
    let baselines: [(&str, &[usize], bool); 11] = [
        ("spelling", &[0], false),
        ("unigram", &[0, 1], true),
        ("bigram", &[0, 2], true),
        ("four", &[0, 3], true),
        ("long", &ALL[..4], true),
        ("lagged_mem", &ALL[..7], true),
        (
            "lagged_graph",
            &[0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17],
            true,
        ),
        ("static_mem", &ALL[..10], false),
        ("memory", &ALL[..10], true),
        ("static", ALL, false),
        ("context", ALL, true),
    ];
    let gates = baselines
        .iter()
        .map(|&(name, idx, c)| (name, fit(&src, idx, c, None)))
        .collect::<BTreeMap<_, _>>();
    let g = &gates["context"];
    let mut reversed = *g;
    reversed.reverse();
    let plan = choose(&src, g);
    println!(
        "{}",
        json!({"schedule":plan,"address":ADDRESS,"source":gates})
    );
    let names: &[&str] = if dev { &SOURCE } else { &TARGET };
    for &name in names {
        let data = read(b, name, "full");
        let test = &data[1024..];
        let mut summary = BTreeMap::new();
        for (&key, gate) in &gates {
            summary.insert(key.to_owned(), score(gate, test));
        }
        summary.insert("misassigned".into(), score(&reversed, test));
        for k in [0, 64, 256, 1024] {
            for (label, prior) in [
                ("scratch", None),
                ("transfer", Some(g)),
                ("wrong", Some(&reversed)),
            ] {
                let gate = fit(&data[..k], ALL, true, prior);
                summary.insert(format!("{label}_{k}"), score(&gate, test));
            }
        }
        if !dev {
            spelling::compare(b, name, &data, g, &mut summary);
            for mode in ["cut", "cheap", "random", "none", "fixed"] {
                let alt = read(b, name, mode);
                for (a, d) in alt.iter().zip(&data) {
                    assert_eq!(a.p[..10], d.p[..10]);
                    assert_eq!((a.group, a.kind), (d.group, d.kind));
                    for i in 0..8 {
                        let kept = match mode {
                            "cheap" => i == plan[a.group],
                            "fixed" => i == 0 && plan[a.group] != 8,
                            _ => false,
                        };
                        if mode != "random" {
                            assert!(
                                (a.p[10 + i] - if kept { d.p[10 + i] } else { d.p[3] }).abs()
                                    < 1e-95
                            );
                        }
                    }
                }
                summary.insert(mode.to_string(), score(g, &alt[1024..]));
            }
        }
        println!("{}", json!({"book":name,"results":summary}));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linear_marginal() {
        let p = std::array::from_fn(|i| i as f64 / N as f64 + 1e-20);
        for ids in [ALL, &ALL[..3], &ALL[..1]] {
            let w = initial(ids);
            assert!((terminal(&p, &w) - dot(&p, &w)).abs() < 1e-12);
        }
    }
    #[test]
    fn empty_support_backs_off() {
        let w = initial(ALL);
        assert_eq!(update(&[], w, 2., None), w);
    }
    #[test]
    fn byte_identity() {
        let sp = Spell::fit(&["Alice", "À", "alice"]).unwrap();
        assert!(sp.prob("💡") > 0.);
        assert_ne!(bytes("À"), bytes("A"));
        assert_ne!(bytes("È"), bytes("É"));
        assert_ne!(sp.prob("Alice"), sp.prob("ALICE"));
    }
    #[test]
    fn refuse_zero_floor() {
        assert!(mix::linear(&[0.], &[1.], 1., 0.).is_err());
    }
    #[test]
    fn context_budget() {
        let mut p = [0.; N];
        p[0] = 0.01;
        p[11] = 0.75;
        let r = Event {
            p,
            group: 2,
            kind: 1,
            unseen: 0.5,
        };
        let selected = choose(&[r], &[initial(ALL); 8]);
        assert_eq!(selected, [8, 8, 1, 8, 8, 8, 8, 8]);
    }
}
