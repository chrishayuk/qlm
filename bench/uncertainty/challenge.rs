use super::*;
use std::collections::BTreeMap;
fn load(p: &Path) -> R<Value> {
    serde_json::from_slice(&fs::read(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
pub(super) fn run(path: &str, out: &Path, orig: &Path) -> R<()> {
    let shell = Shell::new(path, true)?;
    let n = shell.width;
    let v = load(&orig.join("source/lexicon.json"))?;
    let ids = v["vocab"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, t)| (t[0].as_str().unwrap(), i as u32))
        .collect::<BTreeMap<_, _>>();
    let memory = data::read(&orig.join("source/memory.json"), n)?;
    let src = Sources::new(n, &memory)?;
    let frame = load(&orig.join("learn/fitted.json"))?;
    let mut methods = BTreeMap::<String, Vec<f64>>::new();
    for k in ["sparse", "memory"] {
        methods.insert(
            k.into(),
            serde_json::from_value(frame["weights"][k].clone()).map_err(|e| e.to_string())?,
        );
    }
    let x: Table = serde_json::from_value(load(&orig.join("learn/responses.json"))?)
        .map_err(|e| e.to_string())?;
    let mut rng = data::Rng(793313);
    let mut pairs = vec![];
    for i in 0..12 {
        let a = rng.next() as usize % 64;
        let b = (a + 1 + rng.next() as usize % 63) % 64;
        pairs.push([a, b]);
        methods.insert(
            format!("pair{i}"),
            fit::em(&x, &[0, 1, 2, a + 3, b + 3], 32),
        );
    }
    put(
        &out.join("weights.json"),
        &json!({"pairs":pairs,"weights":methods}),
    )?;
    let raw = fs::read_to_string(out.join("documents")).map_err(|e| e.to_string())?;
    let mut docs = vec![];
    let mut seen = 0;
    for line in raw.lines() {
        let t = line
            .split_whitespace()
            .map(|w| ids.get(w).copied().unwrap_or((n - 2) as u32))
            .chain([n as u32 - 1])
            .collect::<Vec<_>>();
        if t.len() > 64 {
            return Err("length".into());
        }
        seen += t.len();
        docs.push(Doc { t, start: 0 });
        if seen >= 3072 {
            break;
        }
    }
    if seen < 3072 {
        return Err("short".into());
    }
    let mut results = vec![];
    stream(&shell, &src, &docs, |table, y, _| {
        let mut labels = BTreeMap::new();
        for (key, w) in &methods {
            let prob = fit::combine(table, w)?;
            labels.insert(key, prob[y]);
        }
        results.push(json!([y, labels]));
        Ok(())
    })?;
    let blank = Shell::new(path, false)?;
    let mut i = 0;
    stream(&blank, &src, &docs, |table, y, _| {
        let p = fit::combine(table, &methods["sparse"])?;
        results[i][1]["removed"] = json!(p[y]);
        i += 1;
        Ok(())
    })?;
    put(&out.join("challenge.json"), &json!(results))
}
