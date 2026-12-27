//! Expanding and local exact memories, each read from the same observed document.
use super::*;
use std::collections::BTreeMap;
const BLOCK: usize = 32;
fn ordered(doc: &qlm_block::compose::Document) -> R<Vec<u32>> {
    let g = doc.graph();
    g.token_sequence()
        .map_err(|e| format!("{e:?}"))?
        .into_iter()
        .map(|id| g.token(id).map(|v| v as u32).ok_or("token".into()))
        .collect()
}
pub(super) fn run(path: &str, out: &Path, file: &str) -> R<()> {
    let clock = Instant::now();
    let (shell, n) = match path {
        "direct128" => (None, 130),
        "direct512" => (None, 514),
        _ => {
            let s = Shell::new(path, false)?;
            let width = s.width;
            (Some(s), width)
        }
    };
    let input = fs::read_to_string(file).map_err(|e| e.to_string())?;
    let words: Vec<_> = input.split_whitespace().collect();
    if words.len() != 9216 {
        return Err("length".into());
    }
    let mut counts = BTreeMap::new();
    for &w in &words[..4096] {
        *counts.entry(w).or_insert(0usize) += 1;
    }
    let mut lexicon = counts.into_iter().collect::<Vec<_>>();
    lexicon.sort_by_key(|&(_, v)| std::cmp::Reverse(v));
    lexicon.truncate(n - 2);
    let ids: BTreeMap<_, _> = lexicon
        .iter()
        .enumerate()
        .map(|(i, (k, _))| (*k, i as u32))
        .collect();
    let mut docs: Vec<Vec<u32>> = vec![];
    let mut x = vec![];
    let mut weights = BTreeMap::<String, Vec<f64>>::new();
    let mut results = vec![];
    let mut cost = 0;
    for (block, chunk) in words.chunks(BLOCK).enumerate() {
        if block == 192 {
            for (name, keep) in [
                ("fixed", (0..3).collect::<Vec<_>>()),
                ("grow", (3..6).collect()),
                ("joint", (0..6).collect()),
                ("recent", (0..9).collect()),
                ("older", (0..6).chain(9..12).collect()),
                ("all", (0..12).collect()),
            ] {
                weights.insert(name.into(), fit::em(&x, &keep, 32));
            }
            let mut swapped = weights["recent"].clone();
            for i in 0..3 {
                swapped.swap(6 + i, 9 + i);
            }
            weights.insert("swapped".into(), swapped);
            put(
                &out.join("fit.json"),
                &json!({"weights":weights,"lexicon":lexicon,"calibration":x}),
            )?;
        }
        let mut session = shell.as_ref().map(Shell::start).transpose()?;
        let mut direct = qlm_block::compose::Document::new(qlm_wgraph::StateBudgets {
            max_nodes: 64,
            max_edges: 80,
            max_dense_values: 64,
        });
        let mut banks = vec![];
        if block >= 128 {
            for past in [
                &docs[..128],
                &docs[..],
                &docs[block - 16..],
                &docs[block - 32..block - 16],
            ] {
                let src = Sources::new(n, past)?;
                cost += src.memory.iter().map(ExactMemory::nbytes).sum::<usize>();
                banks.extend(src.memory);
            }
        }
        for &word in chunk {
            let y = ids.get(word).copied().unwrap_or((n - 2) as u32) as usize;
            if block >= 128 {
                let history = ordered(session.as_ref().map_or(&direct, ComposedSession::document))?;
                let table = banks
                    .iter()
                    .map(|mem| mem.dist(&history))
                    .collect::<R<Table>>()?;
                if block < 192 {
                    x.push(table.iter().map(|p| p[y]).collect());
                } else {
                    let mut scores = serde_json::Map::new();
                    for (label, w) in &weights {
                        let p = fit::combine(&table, w)?;
                        let best = (0..n - 2).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                        scores.insert(label.clone(), json!([p[y], best]));
                    }
                    results.push(json!([y, scores]));
                }
            }
            if let Some(session) = &mut session {
                session.push_unscored_from(y as u32, qlm_wgraph::Mode::Observed)?;
            } else {
                direct.push(y as u32)?;
            }
        }
        docs.push(ordered(
            session.as_ref().map_or(&direct, ComposedSession::document),
        )?);
    }
    put(&out.join("test.json"), &json!(results))?;
    println!(
        "{}",
        json!({"us":clock.elapsed().as_micros(),"table_bytes_built":cost,"test":results.len()})
    );
    Ok(())
}
