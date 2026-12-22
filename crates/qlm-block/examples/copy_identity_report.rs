//! What the copy read finds at every position of a checkpoint's texts, for comparing two engines (PR #297: the
//! copy read matches words by lexical form). Evidence only: it writes no checkpoint.
//! copy_identity_report CK TEXTS MAX_TOKENS     TEXTS: {"id", "text"} a line; one JSON line a position
use qlm_block::compose::{Composition, StepAllowance};
use qlm_block::{Model, Policy, Sections, TextLayer};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// Every copy-read entry of the evidence: an object with its places, features and selection.
fn copies(v: &Value, out: &mut Vec<Value>) {
    match v {
        Value::Object(o) if o.contains_key("places") && o.contains_key("features") => {
            out.push(v.clone())
        }
        Value::Object(o) => o.values().for_each(|x| copies(x, out)),
        Value::Array(a) => a.iter().for_each(|x| copies(x, out)),
        _ => {}
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ck = Checkpoint::open(&a[1]).unwrap();
    let max_tokens: usize = a[3].parse().unwrap();
    let mut sections = Sections::from_checkpoint(&ck).unwrap();
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections).unwrap();
    let model_sections = std::mem::take(&mut sections.model);
    let composition = Composition::from_sections(sections, &ck.vocab)
        .unwrap()
        .of_checkpoint(&ck.id);
    let model = Arc::new(Model::from_checkpoint_base_only_with(&ck, model_sections).unwrap());
    for line in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let ids = match text.encode_document(row["text"].as_str().unwrap()) {
            Ok(ids) => ids,
            Err(e) => {
                println!("{}", json!({"id": row["id"], "refused": format!("{e:?}")}));
                continue;
            }
        };
        let mut s = (composition
            .session(model.clone(), Policy::Threshold, max_tokens)
            .unwrap())
        .with_allowance(StepAllowance::STANDARD);
        for (at, &t) in ids.iter().take(max_tokens).enumerate() {
            let (lp, evidence) = s.next_with_evidence().unwrap();
            let mut found = vec![];
            copies(&evidence.to_json(), &mut found);
            let top = (0..lp.len())
                .max_by(|&i, &j| lp[i].total_cmp(&lp[j]))
                .unwrap();
            let mut h = Sha256::new();
            lp.iter().for_each(|x| h.update(x.to_bits().to_le_bytes()));
            let features: Vec<Value> = found.iter().map(|c| c["features"].clone()).collect();
            let selection: Vec<Value> = found.iter().map(|c| c["selection"].clone()).collect();
            println!(
                "{}",
                json!({"id": row["id"], "at": at, "next": t, "top": top,
                "row": format!("{:x}", h.finalize()), "features": features, "selection": selection})
            );
            s.push_unscored_from(t, Mode::Observed).unwrap();
        }
    }
}
