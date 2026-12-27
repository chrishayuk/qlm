//! QLM cold-session predictions on unlabeled natural prefixes.
//! Only the chosen feedback may filter the viable set.
use super::*;
use crate::index::{Index, N};
use qlm_api::rpc::Engine;
use std::collections::BTreeMap;
fn form(ids: &mut BTreeMap<String, i64>, s: &str) -> i64 {
    let n = ids.len() as i64 + 1;
    *ids.entry(s.into()).or_insert(n)
}
pub(super) fn sample(paths: &[String], data: &str, out: &Path, seed: u64) -> R<()> {
    if paths.len() != 2 || seed == 0 || fs::metadata(data)?.len() > 1 << 20 {
        return Err("expected two hypotheses, seed and bounded inputs".into());
    }
    let docs: Vec<Value> = serde_json::from_slice(&fs::read(data)?)?;
    if docs.is_empty() || !docs.len().is_multiple_of(N) || docs.len() > N * 64 {
        return Err("pool size".into());
    }
    let sessions = paths
        .iter()
        .map(|p| Engine::open(p, 24))
        .collect::<Result<Vec<_>, _>>()?;
    let mut rng = Rng(seed);
    let mut logs = vec![];
    for chunk in docs.as_chunks::<N>().0 {
        let mut ids = BTreeMap::new();
        let mut values = vec![[None; N]; 2];
        let mut refusals = vec![];
        for (j, session) in sessions.iter().enumerate() {
            for (i, doc) in chunk.iter().enumerate() {
                let result = session
                    .run(&json!({"prompt":doc["prompt"],"max_tokens":0,"distribution":true}));
                let reply = match result {
                    Ok(r) => r,
                    Err(e) => {
                        refusals.push(json!([i, j, e.to_string()]));
                        continue;
                    }
                };
                let d = &reply["distribution"];
                let term = &d["evidence"]["decisions"][0]["terms"];
                if d["replay_equal"] != true || term["form"] != "program" {
                    return Err("unverified program".into());
                }
                let word = term["word"].as_u64().ok_or("word")? as usize;
                if term["outcome"] == 1 {
                    values[j][i] = Some(form(&mut ids, d["vocab"][word].as_str().ok_or("vocab")?));
                }
            }
        }
        let index = Index::from_predictions(values);
        let mut order = (0..N).collect::<Vec<_>>();
        rng.permute(&mut order);
        let mut arms = serde_json::Map::new();
        for source in ["corpus", "teacher"] {
            let label = |q: usize| {
                if source == "teacher" {
                    index.values[1][q].unwrap_or(-1)
                } else {
                    chunk[q]["answer"]
                        .as_str()
                        .and_then(|w| ids.get(w).copied())
                        .unwrap_or(-1)
                }
            };
            let (qs, survive, cost) = index.interview(label, &order, 1, None);
            let naive = order[0];
            let a = qs[0];
            let passive: Vec<_> = (0..2)
                .filter(|&i| index.values[i][naive] == Some(label(naive)))
                .collect();
            arms.insert(source.into(),json!({"active":[a,survive[0],label(a)],"passive":[naive,passive,label(naive)],"scans":cost}));
        }
        logs.push(
            json!({"arms":arms,"predictions":index.values.iter().map(|r|r.as_slice()).collect::<Vec<_>>(),"dictionary":ids,"refusals":refusals}),
        );
    }
    write(
        out,
        &json!({"hypotheses":sessions.iter().map(Engine::id).collect::<Vec<_>>(),"pools":logs}),
    )
}
