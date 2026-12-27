use super::*;
use std::collections::BTreeMap;
type Methods = BTreeMap<String, Vec<f64>>;
fn point(n: usize, i: usize) -> Vec<f64> {
    let mut w = vec![0.; n];
    w[i] = 1.;
    w
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn loss(x: &Table, w: &[f64]) -> f64 {
    x.iter().map(|r| -dot(r, w).log2()).sum()
}
pub(super) fn em(x: &Table, keep: &[usize], limit: usize) -> Vec<f64> {
    let mut w = vec![0.; x[0].len()];
    for &i in keep {
        w[i] = 1. / keep.len() as f64;
    }
    for _ in 0..limit {
        let mut next = vec![0.; w.len()];
        for r in x {
            let z = dot(&w, r);
            for &i in keep {
                next[i] += w[i] * r[i] / z;
            }
        }
        for &i in keep {
            w[i] = next[i] / x.len() as f64;
        }
    }
    w
}
pub(super) fn combine(x: &Table, w: &[f64]) -> R<Vec<f64>> {
    let mut acc = vec![];
    let mut mass = 0.;
    for (r, &s) in x.iter().zip(w) {
        if s > 0. {
            mass += s;
            acc = if acc.is_empty() {
                logs(r)
            } else {
                mix::linear(&acc, r, s / mass, 1e-200)?
            };
        }
    }
    let p: Vec<_> = acc.into_iter().map(f64::exp).collect();
    if (mass - 1.).abs() > 1e-9 || (p.iter().sum::<f64>() - 1.).abs() > 1e-9 {
        return Err("mass".into());
    }
    Ok(p)
}
fn fit(x: &Table, wrong: &Table, limit: usize) -> (Methods, Value) {
    let n = x[0].len();
    let base = n - 65;
    let mut m = Methods::new();
    for (i, label) in ["memory1", "memory2", "memory4"]
        .iter()
        .enumerate()
        .take(base + 1)
    {
        m.insert(label.to_string(), point(n, i));
    }
    let all: Vec<_> = (0..n).collect();
    let costs = all
        .iter()
        .map(|&i| loss(x, &point(n, i)))
        .collect::<Vec<_>>();
    for (tag, charge) in [
        ("hard", 0.),
        ("cost5", 5.),
        ("cost10", 10.),
        ("cost20", 20.),
    ] {
        let price = |i: usize| costs[i] + if i > base { charge } else { 0. };
        let pick = all
            .iter()
            .copied()
            .min_by(|&a, &b| price(a).total_cmp(&price(b)))
            .unwrap();
        m.insert(tag.into(), point(n, pick));
    }
    let weak = (base + 1..n)
        .map(|i| em(x, &[base, i], limit))
        .min_by(|a, b| loss(x, a).total_cmp(&loss(x, b)))
        .unwrap();
    m.insert("single".into(), weak);
    m.insert("memory".into(), em(x, &all[..=base], limit));
    m.insert("equal".into(), em(x, &all, 0));
    m.insert("soft".into(), em(x, &all, limit));
    m.insert("wrong".into(), em(wrong, &all, limit));
    let mut shifted = m["soft"].clone();
    shifted[base + 1..].rotate_left(1);
    m.insert("rotated".into(), shifted);
    let mut subset = all[..=base].to_vec();
    let mut ranking = all[base + 1..].to_vec();
    ranking.sort_by(|&a, &b| m["soft"][b].total_cmp(&m["soft"][a]));
    subset.extend_from_slice(&ranking[..2]);
    m.insert("sparse".into(), em(x, &subset, limit));
    let mut removed = m["soft"].clone();
    for i in base + 1..n {
        removed[base] += removed[i];
        removed[i] = 0.;
    }
    m.insert("removed".into(), removed);
    (m, json!(costs))
}
fn get(p: &Path) -> R<Value> {
    serde_json::from_slice(&fs::read(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
pub(super) fn run(path: &str, out: &Path, train: bool, limit: usize) -> R<()> {
    if !(1..=256).contains(&limit) {
        return Err("step bound".into());
    }
    let now = Instant::now();
    let shell = Shell::new(path, true)?;
    let n = shell.width;
    let memory = data::read(&out.join("memory.json"), n)?;
    let start = if memory.is_empty() { 24 } else { 0 };
    let rows = data::read(&out.join(if train { "fit.json" } else { "test.json" }), n)?;
    let docs = rows
        .into_iter()
        .map(|t| Doc { t, start })
        .collect::<Vec<_>>();
    if docs.is_empty()
        || docs.iter().any(|d| d.t.len() <= start)
        || docs.iter().map(|d| d.t.len() - start).sum::<usize>() > 6000
    {
        return Err("cases".into());
    }
    let src = Sources::new(n, &memory)?;
    let base = src.memory.len().max(1) - 1;
    let prep = now.elapsed().as_micros();
    if train {
        let mut x = vec![];
        let mut wrong = vec![];
        let ys: Vec<_> = docs
            .iter()
            .flat_map(|d| d.t[start..].iter().copied())
            .collect();
        stream(&shell, &src, &docs, |rows, y, _| {
            let z = ys[(x.len() + 97) % ys.len()] as usize;
            x.push(rows.iter().map(|r| r[y]).collect::<Vec<_>>());
            wrong.push(rows.iter().map(|r| r[z]).collect::<Vec<_>>());
            Ok(())
        })?;
        let built = now.elapsed().as_micros();
        let (weights, costs) = fit(&x, &wrong, limit);
        let losses = weights
            .iter()
            .map(|(k, w)| (k, loss(&x, w)))
            .collect::<BTreeMap<_, _>>();
        let report = json!({"iterations":limit,"weights":weights,"train_bits":losses,"columns":costs,"n":x.len(),"width":n,"memory_bytes":src.memory.iter().map(ExactMemory::nbytes).sum::<usize>(),"reads":src.reads});
        put(&out.join("fitted.json"), &report)?;
        put(&out.join("responses.json"), &json!(x))?;
        println!(
            "{}",
            json!({"prep":prep,"rows":built-prep,"fit_save":now.elapsed().as_micros()-built})
        );
    } else {
        let log = get(&out.join("fitted.json"))?;
        if log["iterations"] != limit || log["width"] != n || log["reads"] != json!(src.reads) {
            return Err("declaration mismatch".into());
        }
        let methods: Methods =
            serde_json::from_value(log["weights"].clone()).map_err(|e| e.to_string())?;
        let mut records = vec![];
        let mut trace = vec![];
        stream(&shell, &src, &docs, |rows, y, witness| {
            let mut metrics = BTreeMap::new();
            for (name, w) in &methods {
                if w.len() != rows.len() {
                    return Err("arity".into());
                }
                let p = combine(rows, w)?;
                if (p[y] - dot(w, &rows.iter().map(|r| r[y]).collect::<Vec<_>>())).abs() > 1e-9 {
                    return Err("fit parity".into());
                }
                let best = (0..n).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                let word = (0..n - 2).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                metrics.insert(
                    name,
                    json!([p[y], best, word, p[n - 1], dot(&p, &p) + 1. - 2. * p[y]]),
                );
            }
            if !witness.is_empty() {
                trace.push(json!([records.len(), witness]));
            }
            records.push(json!([y, metrics]));
            Ok(())
        })?;
        let mut cold = vec![];
        let blank = Shell::new(path, false)?;
        stream(&blank, &src, &docs[..docs.len().min(8)], |rows, y, _| {
            if rows[base + 1..].iter().any(|r| {
                r.iter()
                    .zip(&rows[base])
                    .any(|(x, z)| (x - z).abs() > 1e-11)
            }) {
                return Err("edge effect".into());
            }
            let p = combine(rows, &methods["soft"])?;
            cold.push(p[y]);
            Ok(())
        })?;
        for (i, p) in cold.iter().enumerate() {
            if (records[i][1]["removed"][0].as_f64().unwrap() - p).abs() > 1e-9 {
                return Err("ablation".into());
            }
        }
        println!(
            "{}",
            json!({"test_us":now.elapsed().as_micros(),"cold":cold.len()})
        );
        put(
            &out.join("scores.json"),
            &json!({"trace":trace,"scores":records,"cold":cold}),
        )?;
    }
    Ok(())
}
