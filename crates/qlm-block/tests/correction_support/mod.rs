//! What the correction measurements share: a checkpoint opened as qlm run opens it, sessions given ids, the stream
//! of real story ids. Measurement code only.
#![allow(dead_code)]
use qlm_block::compose::{ComposedSession, Composition};
use qlm_block::spell::TextLayer;
use qlm_block::{Model, Policy, Sections};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub type Session = ComposedSession<Arc<Model>>;

pub struct Opened {
    pub model: Arc<Model>,
    pub composition: Composition,
    pub text: TextLayer,
    pub occurrences: Option<qlm_block::occurrence::Form>,
    pub max_tokens: usize,
}

/// As qlm_api::load (qlm run): sections, text layer, composition of the checkpoint, the base model.
pub fn open(path: &str) -> Opened {
    let ck = Checkpoint::open(path).unwrap();
    let mut sections = Sections::from_checkpoint(&ck).unwrap();
    let text = TextLayer::for_sections(ck.vocab.clone(), &sections).unwrap();
    let occurrences = sections.occurrences.clone();
    let model_sections = std::mem::take(&mut sections.model);
    let composition = Composition::from_sections(sections, &ck.vocab)
        .unwrap()
        .of_checkpoint(&ck.id);
    let model = Model::from_checkpoint_base_only_with(&ck, model_sections).unwrap();
    let max_tokens = composition.graph_call_limit().map_or(4096, |n| 4096.min(n));
    Opened {
        model: Arc::new(model),
        composition,
        text,
        occurrences,
        max_tokens,
    }
}

impl Opened {
    pub fn session(&self) -> Session {
        (self.composition)
            .session(self.model.clone(), Policy::Threshold, self.max_tokens)
            .unwrap()
    }

    /// A session given ids, read before each push (as generation reads), not after the last.
    pub fn pushed(&self, ids: &[u32]) -> Session {
        let progress = std::env::var("QLM_CORRECTION_PROGRESS").is_ok();
        let start = Instant::now();
        let mut s = self.session();
        for (n, &t) in ids.iter().enumerate() {
            if progress && n % 500 == 0 && n > 0 {
                eprintln!("  pushed {n} in {:.1} s", start.elapsed().as_secs_f64());
            }
            s.next_log_probs().unwrap();
            s.push_unscored_from(t, Mode::Statistical).unwrap();
        }
        s
    }
}

pub fn bits(p: &[f64]) -> Vec<u64> {
    p.iter().map(|x| x.to_bits()).collect()
}

pub fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

/// Successive stories' prompt_ids then ids.
pub fn stream(path: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        for k in ["prompt_ids", "ids"] {
            for x in v[k].as_array().unwrap() {
                out.push(x.as_u64().unwrap() as u32);
            }
        }
    }
    out
}

/// An ordinary word: letters only.
pub fn ordinary(vocab: &[String], t: u32) -> bool {
    (vocab.get(t as usize))
        .is_some_and(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_alphabetic()))
}
