//! GRAPH-DEPENDENCE-001. Only consume completed production log probabilities.
use serde_json::{json, Value};
use std::time::Instant;

pub struct Arm {
    pub rows: Vec<Vec<f64>>,
    pub witness: Value,
    pub micros: u128,
}

pub fn measure(f: impl FnOnce() -> (Vec<Vec<f64>>, Value)) -> Arm {
    let start = Instant::now();
    let (rows, witness) = f();
    Arm {
        rows,
        witness,
        micros: start.elapsed().as_micros(),
    }
}

pub enum Expect {
    Equal,
    Lower,
    /// Every listed target has a strict direction, in position order.
    /// True means the edit decreases its probability.
    Directions(&'static [bool]),
}

pub fn signed_bits(a: f64, b: f64) -> f64 {
    (a - b) / std::f64::consts::LN_2
}

fn bits(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!("undefined")
    } else if x > 0. {
        json!("+inf")
    } else {
        json!("-inf")
    }
}

pub fn compare(name: &str, targets: &[u32], full: &Arm, edit: &Arm, expect: Expect) -> f64 {
    let population = include_str!("../../../../bench/graph-dependence-001/population.tsv");
    let expected = population
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .find(|(case, _)| *case == name)
        .expect("unregistered benchmark cell")
        .1;
    assert_eq!(
        expected,
        targets
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let n = targets.len();
    assert!(n > 0);
    assert_eq!((full.rows.len(), edit.rows.len()), (n, n));
    let mut changed = 0;
    let mut lower = 0;
    let mut matched = 0;
    if let Expect::Directions(directions) = expect {
        assert_eq!(directions.len(), n, "{name}");
    }
    let mut terms = vec![];
    let mut delta = 0.;
    let mut loss = [0., 0.];
    let mut correct = [0, 0];
    for (i, &target) in targets.iter().enumerate() {
        let t = target as usize;
        let (a, b) = (&full.rows[i], &edit.rows[i]);
        assert_eq!(a.len(), b.len());
        for (k, row) in [a, b].iter().enumerate() {
            assert!((row.iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-9);
            loss[k] -= row[t] / std::f64::consts::LN_2;
            correct[k] += usize::from(row.iter().enumerate().all(|(j, &x)| j == t || x < row[t]));
        }
        let moved = a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits());
        changed += usize::from(moved);
        lower += usize::from(a[t] > b[t]);
        if let Expect::Directions(directions) = expect {
            matched += usize::from(if directions[i] {
                a[t] > b[t]
            } else {
                a[t] < b[t]
            });
        }
        delta += signed_bits(a[t], b[t]);
        terms.push(json!({"target":t,"changed":moved,"bits":bits(signed_bits(a[t],b[t]))}));
    }
    let count = n as f64;
    let (origin, read) = match name.split('/').next().unwrap() {
        "arithmetic" => ("supplied-results", "numeric/final"),
        "reuse" => ("constructed-results", "numeric/final"),
        "ids" => ("constructed-slots", "slot"),
        "history" | "coreference" | "language" | "ownership" | "alternatives" => {
            ("constructed-slots", "slot/final")
        }
        _ => panic!("undeclared provenance"),
    };
    println!(
        "GD001 {}",
        json!({
            "case":name, "origin":origin, "policy":"supplied", "read":read,
            "scheduled":n, "paired":n, "refused":0, "changed":changed,
            "share_changed":changed as f64/count,
            "bits_sum":bits(delta), "bits_per_token":(n>1).then(||bits(delta/count)),
            "probe_bits":(n==1).then(||bits(delta)),
            "permutation_scope":name.starts_with("ids/").then_some("detached-slot-fixed-token-order"),
            "cross_entropy":loss.map(|l|bits(l/count)),
            "top1_accuracy":correct.map(|c|c as f64/count),
            "direction_accuracy":match expect {Expect::Lower=>Some(lower as f64/count),Expect::Directions(_)=>Some(matched as f64/count),Expect::Equal=>None},
            "target_decreased":lower,
            "expected":match expect {
                Expect::Equal=>json!("equal"),Expect::Lower=>json!("decrease"),
                Expect::Directions(ds)=>json!(ds.iter().map(|&d|if d {"decrease"} else {"increase"}).collect::<Vec<_>>())
            },
            "positions":terms, "elapsed_us":[full.micros,edit.micros],
            "witnesses":[full.witness,edit.witness]
        })
    );
    match expect {
        Expect::Equal => assert_eq!(changed, 0, "{name}"),
        Expect::Lower => assert_eq!(lower, n, "{name}"),
        Expect::Directions(_) => assert_eq!(matched, n, "{name}"),
    }
    delta / count
}
