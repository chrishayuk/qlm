//! Evaluation only. Score every observed token including sentence boundaries on the spent public panel.
use qlm_block::{compose::Composition, Model, Policy, Sections, TextLayer};
use qlm_format::Checkpoint;
use qlm_block::state::Mode;
use rayon::prelude::*;
fn main() {
    let a: Vec<_> = std::env::args().collect();
    let ck = Checkpoint::open(std::path::Path::new(&a[1])).unwrap();
    let mut sections = Sections::from_checkpoint(&ck).unwrap();
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections).unwrap();
    let model =
        Model::from_checkpoint_base_only_with(&ck, std::mem::take(&mut sections.model)).unwrap();
    let comp = Composition::from_sections(sections, &ck.vocab)
        .unwrap()
        .of_checkpoint(&ck.id);
    let data = std::fs::read_to_string(&a[2]).unwrap();
    let inputs: Vec<_> = data.lines().collect();
    assert_eq!(inputs.len(), 320);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a[3].parse().unwrap())
        .build()
        .unwrap();
    let scored: Vec<_> = pool.install(|| {
        inputs
            .par_iter()
            .map(|line| {
                let r: serde_json::Value = serde_json::from_str(line).unwrap();
                let t = r["text"].as_str().unwrap();
                let ids = text.encode(t).unwrap();
                assert!(ids.len() < 4096);
                let mut s = comp
                    .session(&model, Policy::Threshold, ids.len() + 1)
                    .unwrap();
                let mut cost = 0.;
                for id in ids {
                    cost -= s.next_log_probs().unwrap()[id as usize];
                    s.push_unscored_from(id, Mode::Observed).unwrap();
                }
                (cost, t.split_whitespace().count())
            })
            .collect()
    });
    let nats = scored.iter().map(|v| v.0).sum::<f64>();
    let words = scored.iter().map(|v| v.1).sum::<usize>();
    println!(
        "{}",
        serde_json::json!({"id":ck.id,"n":scored.len(),"words":words,"ppl":(nats/words as f64).exp(),"scores":scored})
    );
}
