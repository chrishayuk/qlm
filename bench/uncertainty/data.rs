use super::*;
use std::collections::BTreeMap;
pub(super) struct Doc {
    pub t: Vec<u32>,
    pub start: usize,
}
pub(super) fn read(file: &Path, width: usize) -> R<Vec<Vec<u32>>> {
    let data = fs::read(file).map_err(|e| e.to_string())?;
    let rows: Vec<Vec<u32>> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    if rows.len() > 6000
        || rows
            .iter()
            .any(|r| r.is_empty() || r.len() > 64 || r.iter().any(|&w| w as usize >= width))
    {
        return Err("input limits".into());
    }
    Ok(rows)
}
pub(super) struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}
pub(super) fn generate(path: &str, out: &Path, seed: u64) -> R<()> {
    let shell = Shell::new(path, true)?;
    let n = shell.width;
    if seed == 0 || n != 18 {
        return Err("fixture".into());
    }
    let mut rng = Rng(seed);
    for _ in 0..12 {
        rng.next();
    }
    let a = rng.next() as usize % 64;
    let b = (a + 1 + rng.next() as usize % 63) % 64;
    let (p, q) = (reader(n, a), reader(n, b));
    let bg = vec![1. / n as f64; n];
    let draw = |r: &Read, g: &qlm_wgraph::Graph| -> R<Vec<f64>> {
        Ok(r.predict(g, &logs(&bg), |_| {})
            .map_err(|e| format!("{e:?}"))?
            .into_iter()
            .map(f64::exp)
            .collect())
    };
    let mut oracle = vec![];
    for (name, count) in [("fit", 1024), ("test", 768)] {
        let mut docs = vec![];
        for _ in 0..count {
            let mut g = shell.start()?;
            let mut doc = vec![];
            for _ in 0..24 {
                let w = (rng.next() % 16) as u32;
                doc.push(w);
                g.push_unscored_from(w, qlm_wgraph::Mode::Observed)?;
            }
            let x = g.document().graph();
            let u = draw(&p, &x)?;
            let v = draw(&q, &x)?;
            let prob = mix::linear(&mix::linear(&logs(&u), &v, 0.35, 1e-100)?, &bg, 0.1, 1e-100)?
                .into_iter()
                .map(f64::exp)
                .collect::<Vec<_>>();
            let mut f = (rng.next() >> 11) as f64 / 9007199254740992.;
            let y = prob
                .iter()
                .position(|&m| {
                    f -= m;
                    f < 0.
                })
                .ok_or("sample")?;
            doc.push(y as u32);
            docs.push(doc);
            if name == "test" {
                oracle.push(prob);
            }
        }
        put(&out.join(format!("{name}.json")), &json!(docs))?;
    }
    put(
        &out.join("truth.json"),
        &json!({"seed":seed,"a":a,"b":b,"probs":oracle}),
    )?;
    put(&out.join("memory.json"), &json!([]))
}
pub(super) fn text(path: &str, out: &Path, file: &str, kind: &str) -> R<()> {
    let n = Shell::new(path, true)?.width;
    let raw = fs::read_to_string(file).map_err(|e| e.to_string())?;
    let mut split = raw
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>());
    let mut take = |limit: usize| -> R<Vec<Vec<&str>>> {
        let mut docs = vec![];
        let mut k = 0;
        while k < limit {
            let s = split.next().ok_or("insufficient sentences")?;
            if s.is_empty() || s.len() > 60 {
                return Err("sentence bound".into());
            }
            k += s.len() + 1;
            docs.push(s);
        }
        Ok(docs)
    };
    let memory = take(8192)?;
    let fit = take(2048)?;
    let test = take(2048)?;
    let mut counts = BTreeMap::new();
    for &w in memory.iter().flatten() {
        *counts.entry(w).or_insert(0usize) += 1;
    }
    let mut words = counts.into_iter().collect::<Vec<_>>();
    words.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    words.truncate(n - 2);
    let ids = words
        .iter()
        .enumerate()
        .map(|(i, (w, _))| (*w, i as u32))
        .collect::<BTreeMap<_, _>>();
    for (name, docs) in [("memory", memory), ("fit", fit), ("test", test)] {
        let outdocs = docs
            .iter()
            .map(|r| {
                r.iter()
                    .map(|w| ids.get(w).copied().unwrap_or((n - 2) as u32))
                    .chain([n as u32 - 1])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        put(&out.join(format!("{name}.json")), &json!(outdocs))?;
    }
    put(
        &out.join("lexicon.json"),
        &json!({"kind":kind,"vocab":words}),
    )
}
