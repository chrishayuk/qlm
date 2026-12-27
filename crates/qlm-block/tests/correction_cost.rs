//! Correction cost (a measurement, not a contract): what one past-token correction (GraphEditRequest::TokenSet)
//! costs in a composed session opened as qlm run opens a checkpoint, against an independent cold rebuild from the
//! edited token list. Each next distribution after the edit is checked bit for bit against the cold session's.
//!
//! Ignored: it needs a checkpoint and a qlm run output file, named by the environment.
//!   QLM_CORRECTION_CKPT   a format 3 checkpoint directory
//!   QLM_CORRECTION_IDS    a qlm run output (header line, then answers with "prompt_ids" and "ids")
//!   QLM_CORRECTION_LENGTHS (optional) comma-separated lengths, default 200,1000,3000
//!   QLM_CORRECTION_REPS   (optional) repetitions per measurement, default 3
//!   QLM_CORRECTION_POSITIONS (optional) comma-separated of early, middle, late; default all three
use qlm_block::compose::edit_request::{GraphEditError, GraphEditRequest};
use qlm_block::compose::{ComposedSession, Composition};
use qlm_block::spell::TextLayer;
use qlm_block::{Model, Policy, Sections};
use qlm_format::Checkpoint;
use qlm_wgraph::Mode;
use std::sync::Arc;
use std::time::{Duration, Instant};

type Session = ComposedSession<Arc<Model>>;

/// Later tokens pushed after the edit in both sessions, each next distribution compared.
const LATER: usize = 5;

struct Opened {
    model: Arc<Model>,
    composition: Composition,
    text: TextLayer,
    occurrences: Option<qlm_block::occurrence::Form>,
    max_tokens: usize,
}

/// As qlm_api::load (qlm run): sections, text layer, composition of the checkpoint, the base model.
fn open(path: &str) -> Opened {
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
    fn session(&self) -> Session {
        (self.composition)
            .session(self.model.clone(), Policy::Threshold, self.max_tokens)
            .unwrap()
    }

    /// A session given ids, read before each push (as generation reads), not after the last.
    fn pushed(&self, ids: &[u32]) -> Session {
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

fn bits(p: &[f64]) -> Vec<u64> {
    p.iter().map(|x| x.to_bits()).collect()
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

/// Successive stories' prompt_ids then ids.
fn stream(path: &str) -> Vec<u32> {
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
fn ordinary(vocab: &[String], t: u32) -> bool {
    (vocab.get(t as usize))
        .is_some_and(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_alphabetic()))
}

#[test]
#[ignore]
fn correction_cost_against_cold_rebuild() {
    let ckpt = std::env::var("QLM_CORRECTION_CKPT").expect("QLM_CORRECTION_CKPT");
    let ids_path = std::env::var("QLM_CORRECTION_IDS").expect("QLM_CORRECTION_IDS");
    let lengths: Vec<usize> = std::env::var("QLM_CORRECTION_LENGTHS")
        .unwrap_or_else(|_| "200,1000,3000".into())
        .split(',')
        .map(|n| n.trim().parse().unwrap())
        .collect();
    let reps: usize = std::env::var("QLM_CORRECTION_REPS").map_or(3, |n| n.parse().unwrap());
    let positions: Vec<String> = std::env::var("QLM_CORRECTION_POSITIONS")
        .unwrap_or_else(|_| "early,middle,late".into())
        .split(',')
        .map(|p| p.trim().to_string())
        .collect();
    let o = open(&ckpt);
    let vocab = o.text.vocab().to_vec();
    let end = o.model.end() as u32;
    let all = stream(&ids_path);
    println!(
        "checkpoint {ckpt}: end {end}, max_tokens {}, stream {} ids, occurrence read {}",
        o.max_tokens,
        all.len(),
        o.occurrences.is_some()
    );
    println!("L\tpos\tidx\told->new\tT_build_ms\tT_edit_ms\tT_apply_ms\tT_cold_ms\tedit/cold\treplays\ttransitions\tbits_next\tbits_later");
    for &l in &lengths {
        assert!(
            l + LATER <= all.len() && l + LATER <= o.max_tokens,
            "length {l}"
        );
        let ids = &all[..l];
        let later = &all[l..l + LATER];
        // qlm run binds the occurrence read to the prompt's text when it has novel words; these ids are all base
        // vocabulary, so there is nothing to bind (checked)
        if let Some(occ) = &o.occurrences {
            let decoded = o.text.decode(ids).unwrap();
            let bound = occ.bind_prefix(&o.model, &o.text, &decoded);
            assert!(
                matches!(bound, Ok(None)),
                "the occurrence read would rebind this text"
            );
        }
        let last_end = ids
            .iter()
            .rposition(|&t| t == end)
            .expect("a completed sentence");
        let prev_end = ids[..last_end]
            .iter()
            .rposition(|&t| t == end)
            .map_or(0, |i| i + 1);
        let targets = [
            ("early", l / 20, last_end),
            ("middle", l / 2, last_end),
            ("late", prev_end, last_end),
        ];
        for (name, from, upto) in targets {
            if !positions.iter().any(|p| p == name) {
                continue;
            }
            // each rep: build (timed), one edit and the next read (timed), a cold build of the edited ids (timed). The
            // first rep chooses the word: the first ordinary word at or after "from" in a completed sentence that the
            // edit accepts (a refusal is typed and leaves the session unchanged, so the same session goes on)
            let (mut builds, mut edits, mut colds) = (Vec::new(), Vec::new(), Vec::new());
            let mut applies = Vec::new();
            let (mut replays, mut transitions) = (0, 0);
            let (mut same_next, mut same_later) = (true, true);
            let mut chosen: Option<(usize, u32)> = None;
            for _ in 0..reps {
                let t = Instant::now();
                let mut s = o.pushed(ids);
                builds.push(t.elapsed());
                transitions = s.transitions().count();
                let r0 = s.replays_run();
                let candidates: Vec<usize> = match chosen {
                    Some((i, _)) => vec![i],
                    None => (from..upto).filter(|&i| ordinary(&vocab, ids[i])).collect(),
                };
                let mut elapsed = None;
                for i in candidates {
                    let new = (["dog", "cat", "tree"].iter())
                        .map(|w| vocab.iter().position(|v| v == w).unwrap() as u32)
                        .find(|&n| n != ids[i])
                        .unwrap();
                    let node = s.document().graph().token_nodes()[i];
                    let t = Instant::now();
                    match s.apply_graph_edit(GraphEditRequest::TokenSet { node, token: new }) {
                        Ok(()) => {
                            chosen = Some((i, new));
                            elapsed = Some(t);
                            break;
                        }
                        Err(e @ GraphEditError::MentionsQuantity { .. }) => {
                            println!("refused at {i} ({}): {e}", vocab[ids[i] as usize]);
                        }
                        Err(e) => panic!("refused at {i}: {e:?}"),
                    }
                }
                let t = elapsed.expect("an editable word");
                applies.push(t.elapsed());
                let after = s.next_log_probs().unwrap();
                edits.push(t.elapsed());
                replays = s.replays_run() - r0;
                let (i, new) = chosen.unwrap();
                let mut edited: Vec<u32> = ids.to_vec();
                edited[i] = new;
                let t = Instant::now();
                let mut cold = o.pushed(&edited);
                let reference = cold.next_log_probs().unwrap();
                colds.push(t.elapsed());
                eprintln!(
                    "  rep: build {:.1} ms, edit {:.1} ms, cold {:.1} ms, bits {}",
                    builds.last().unwrap().as_secs_f64() * 1e3,
                    edits.last().unwrap().as_secs_f64() * 1e3,
                    colds.last().unwrap().as_secs_f64() * 1e3,
                    bits(&after) == bits(&reference)
                );
                same_next &= bits(&after) == bits(&reference);
                for &tok in later {
                    s.push_unscored_from(tok, Mode::Statistical).unwrap();
                    cold.push_unscored_from(tok, Mode::Statistical).unwrap();
                    same_later &=
                        bits(&s.next_log_probs().unwrap()) == bits(&cold.next_log_probs().unwrap());
                }
            }
            let (i, new) = chosen.unwrap();
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let (b, e, c) = (median(builds), median(edits), median(colds));
            println!(
                "{l}\t{name}\t{i}\t{}->{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.3}\t{replays}\t{transitions}\t{same_next}\t{same_later}",
                vocab[ids[i] as usize],
                vocab[new as usize],
                ms(b),
                ms(e),
                ms(median(applies)),
                ms(c),
                ms(e) / ms(c),
            );
            assert!(same_next && same_later, "bits differ at L {l} {name}");
        }
    }
}
