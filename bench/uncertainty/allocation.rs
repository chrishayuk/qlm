//! Offline evaluator. Only historical trials estimate action values.
//! Query and synthesis work are counterfactual debits, all arms were actually run.
use qlm_block::select::backoff;
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error>>;
fn read(d: &Path, name: &str) -> R<Value> {
    Ok(serde_json::from_slice(&fs::read(d.join(name))?)?)
}
fn feature(l: &Value, y: &Value, full: bool) -> (usize, usize) {
    let unique = |keys: Vec<usize>| {
        keys.iter()
            .map(|&i| y[i].as_i64().unwrap())
            .collect::<BTreeSet<_>>()
            .len()
    };
    let a = unique(
        l["active"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect(),
    );
    let k = l["active_sizes"][3].as_u64().unwrap().min(2) as usize;
    (
        k * 4 + a - 1,
        if full {
            unique((0..33).collect()) / 4
        } else {
            0
        },
    )
}
fn value(s: &Value, arm: &str) -> f64 {
    if s[arm].is_null() {
        0.
    } else if s[arm]["test"][0] == 128 {
        1.
    } else {
        -1.
    }
}
fn cost(l: &Value, arm: &str, price: f64) -> f64 {
    let q = if arm == "active4" || arm == "pass" {
        4.
    } else {
        33.
    };
    price * (q * 0.002 + l[arm]["steps"].as_f64().unwrap_or(0.) * 5e-8)
}
struct Trial {
    l: Value,
    s: Value,
    early: usize,
    late: usize,
}
fn training(root: &Path) -> R<Vec<Trial>> {
    let mut rows = vec![];
    for d in ["137111", "146285", "153741"] {
        let b = root.join("history").join(d);
        let logs = read(&b, "learner/selection.json")?;
        let y = read(&b, "learner/feedback.json")?;
        let labels = read(&b, "verify/held.json")?;
        for i in 0..175 {
            let l = &logs["logs"][i];
            let (early, late) = feature(l, &y[i], true);
            rows.push(Trial {
                l: l.clone(),
                s: labels["outputs"][i]["scores"].clone(),
                early,
                late,
            });
        }
    }
    Ok(rows)
}
fn table(rows: &[(usize, Vec<f64>)], bins: usize) -> Vec<Vec<f64>> {
    (0..bins)
        .map(|k| {
            (0..rows[0].1.len())
                .map(|a| {
                    let prior = rows.iter().map(|r| r.1[a]).sum::<f64>() / rows.len() as f64;
                    let subset = rows.iter().filter(|r| r.0 == k);
                    backoff(
                        subset.clone().map(|r| r.1[a]).sum(),
                        subset.count() as f64,
                        8.,
                        prior,
                    )
                })
                .collect()
        })
        .collect()
}
fn arg(v: &[f64]) -> usize {
    (0..v.len())
        .reduce(|a, b| if v[b] > v[a] { b } else { a })
        .unwrap()
}
const LATE: [&str; 3] = ["stop", "fresh", "compose"];
fn train(data: &[Trial], price: f64) -> Value {
    let late = table(
        &data
            .iter()
            .filter(|r| r.s["full"].is_null())
            .map(|r| {
                (
                    r.late,
                    LATE.iter()
                        .map(|arm| value(&r.s, arm) - cost(&r.l, arm, price))
                        .collect(),
                )
            })
            .collect::<Vec<_>>(),
        9,
    );
    let early = table(
        &data
            .iter()
            .map(|r| {
                let arm = if !r.s["full"].is_null() {
                    "full"
                } else {
                    LATE[arg(&late[r.late])]
                };
                (
                    r.early,
                    ["pass", "active4", arm]
                        .iter()
                        .map(|a| value(&r.s, a) - cost(&r.l, a, price))
                        .collect(),
                )
            })
            .collect::<Vec<_>>(),
        12,
    );
    json!({"price":price,"early":early,"late":late,"early_choice":early.iter().map(|v|["pass","active4","ask"][arg(v)]).collect::<Vec<_>>(),"late_choice":late.iter().map(|v|LATE[arg(v)]).collect::<Vec<_>>()})
}
fn decide(l: &Value, y: &Value, model: &Value) -> Value {
    let (key, _) = feature(l, y, false);
    let action = model["early_choice"][key].as_str().unwrap();
    let ask = || {
        let (_, late) = feature(l, y, true);
        model["late_choice"][late].as_str().unwrap()
    };
    let fallback = |a: &str| {
        if !l["answers"]["full"].is_null() {
            "full".to_owned()
        } else {
            a.to_owned()
        }
    };
    let pick = if action == "ask" {
        fallback(ask())
    } else {
        action.to_owned()
    };
    json!({"learned":pick,"always":"active4","decline":"pass","full":"full","fresh":fallback("fresh"),"compose":fallback("compose"),"late_only":fallback(ask()),"one_or_ask":if l["active_sizes"][3]==1{"active4".into()}else{fallback(ask())}})
}
fn main() -> R<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let root = Path::new(&args[1]);
    let (name, data) = match args[2].as_str() {
        "train" => {
            let hist = training(root)?;
            (
                "allocation.json",
                json!([train(&hist, 1.), train(&hist, 10.)]),
            )
        }
        "choose" => {
            let models = read(root, "allocation.json")?;
            let mut cases = vec![];
            for seed in ["313901", "324771", "357991"] {
                let b = root.join("future").join(seed);
                let logs = read(&b, "learner/selection.json")?;
                let y = read(&b, "learner/feedback.json")?;
                for i in 0..175 {
                    cases.push(json!({"bank":seed,"i":i,"plans":models.as_array().unwrap().iter().map(|m|decide(&logs["logs"][i],&y[i],m)).collect::<Vec<_>>() }));
                }
            }
            ("plans.json", json!(cases))
        }
        _ => return Err("train or choose".into()),
    };
    let out = fs::File::create_new(root.join(name))?;
    serde_json::to_writer(std::io::BufWriter::new(out), &data)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn early_sees_only_paid_answers() {
        let mut y = json!(vec![0; 33]);
        let l = json!({"active":[1,2,3,4],"active_sizes":[3,2,1,1]});
        let before = feature(&l, &y, false);
        for i in 5..33 {
            y[i] = json!(i);
        }
        assert_eq!(before, feature(&l, &y, false));
        assert_ne!(feature(&l, &y, true).1, 0);
    }
    #[test]
    fn no_hindsight() {
        let data = vec![(0, vec![1., -1.]), (0, vec![0., 1.])];
        let t = table(&data, 2);
        assert_eq!(t[1], [0.5, 0.]);
        assert_eq!(arg(&[1., 1.]), 0);
    }
}
