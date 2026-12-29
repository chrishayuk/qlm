//! The cost of one long document on a checkpoint: nodes, edges, time per pushed token and per prediction.
//!
//! Compiles against a base revision as well: copy this file into that tree, and compare the two builds. Peak memory
//! is the process's (`/usr/bin/time -l`).
//!
//! ```text
//! long_document CKPT TOKENS [EVERY]            every EVERY-th sentence says a word the vocabulary lacks (0: none)
//! ```
use qlm_block::compose::Composition;
use qlm_block::spell::TextLayer;
use qlm_block::state::Mode;
use qlm_block::{Model, Policy, Sections};
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

const SENTENCES: [&str; 4] = [
    "Lily went to the park with her dog.",
    "The dog ran after a big red ball.",
    "Tom saw the ball under a tree and was happy.",
    "They played all day and then went home.",
];
/// Predictions are timed at this many positions, evenly spaced.
const PREDICTIONS: usize = 20;
/// Pushes are reported in this many equal parts: a cost that grows with the document shows.
const PARTS: usize = 4;

/// A word no vocabulary has, another one for each `i`.
fn absent(i: usize) -> String {
    let letter = |k: usize| char::from(b'a' + (i / 26usize.pow(k as u32) % 26) as u8);
    format!("zqx{}{}{}", letter(2), letter(1), letter(0))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).ok_or("no checkpoint")?;
    let tokens: usize = args.get(2).ok_or("no token count")?.parse()?;
    let every: usize = args.get(3).map_or(Ok(0), |s| s.parse())?;
    let ck = qlm_format::Checkpoint::open(path)?;
    let sections = Sections::from_checkpoint(&ck)?;
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections)?;
    let composition = Composition::from_sections(sections, &ck.vocab)?.of_checkpoint(&ck.id);
    let model = Arc::new(Model::from_checkpoint_base_only(&ck)?);
    let mut ids = vec![];
    for i in 0.. {
        if ids.len() >= tokens {
            break;
        }
        ids.extend(text.encode_document(SENTENCES[i % SENTENCES.len()])?);
        if every > 0 && i % every == 0 {
            ids.extend(text.encode_document(&format!("{} was there.", absent(i / every)))?);
        }
    }
    ids.truncate(tokens);
    let mut s = composition.session(model, Policy::Threshold, tokens)?;
    let (mut push, mut predict) = (vec![], vec![]);
    let gap = (tokens / PREDICTIONS).max(1);
    for (i, &id) in ids.iter().enumerate() {
        let t = Instant::now();
        s.push_unscored_from(id, Mode::Observed)?;
        push.push(t.elapsed().as_secs_f64());
        if (i + 1) % gap == 0 {
            let t = Instant::now();
            s.next_log_probs()?;
            predict.push(t.elapsed().as_secs_f64());
        }
    }
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len().max(1) as f64;
    let parts: Vec<f64> = push.chunks(tokens.div_ceil(PARTS)).map(mean).collect();
    let g = s.document().graph();
    let edges: usize = (0..g.len()).map(|n| g.outgoing(n).as_slice().len()).sum();
    let report = json!({"checkpoint_id": ck.id, "ids": ids.len(), "tokens": g.token_nodes().len(),
        "nodes": g.len(), "edges": edges, "push_s": mean(&push), "push_s_by_part": parts,
        "prediction_s": mean(&predict)});
    println!("{report}");
    Ok(())
}
