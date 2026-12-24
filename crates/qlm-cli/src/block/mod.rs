//! `qlm block ...`: the embedding-native block (FBLOCK) from an immutable checkpoint.
//!
//! ```text
//! qlm block inspect  CKPT
//! qlm block predict  CKPT "once upon a time" [--top 10]
//! qlm block explain  CKPT "the girl named" [--top 5] [--attend J]
//! qlm block probe    CKPT "the girl named lily ... named" --arm A0|A1|A2|A3a|A3b [--node J]
//! qlm block trace    CKPT "a girl named lily saw a cat ."
//! qlm block generate CKPT [--prompt "the dog"] [--seed 42] [--samples 5] [--max 40]
//! qlm block score    CKPT FILE [--tokens OUT] [--session]
//! qlm block bench    CKPT [--sentences 500] [--seed 1]
//! ```
//!
//! A checkpoint with composition sections (exact memory, slots, spell, numeric read, ...) is
//! refused: this command runs the base model only, never a composed session. `--base-only`
//! (after the positional arguments) runs its base model alone and says so on stderr.
//!
//! Text is normalised as the training data was (`q-lm/tools/ts_prep.py`): lowercase; tokens are
//! runs of letters, runs of digits, or single other characters; words outside the vocabulary
//! become `<unk>`. The model is sentence-level: a prefix is the start of one sentence.
//!
//! Layout: this module loads the checkpoint and dispatches the subcommands; `text` (the training
//! data's tokenisation and the vocabulary), `report` (the explain and probe reports).

mod report;
pub mod story;
mod text;

use qlm_block::{Mode, Model, Policy, Session};
use qlm_format::Checkpoint;
use report::{explain, probe};
use std::time::Instant;
use text::{ids, word};

pub(crate) fn fail(msg: &str) -> ! {
    eprintln!("qlm: {msg}");
    std::process::exit(2)
}

pub(crate) struct Loaded {
    ck: Checkpoint,
    m: Model,
    /// The engine's text layer over the checkpoint's vocabulary (closed: `<unk>` for unknown words).
    text: qlm_block::spell::TextLayer,
}

/// Open the checkpoint and its model. The CLI runs the base model only (no composed session), so a
/// checkpoint with composition sections is refused unless `--base-only` is given, which says
/// on stderr that the composition is not run.
pub(crate) fn load(path: &str, args: &[String]) -> Loaded {
    let ck = Checkpoint::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let base_only = args.iter().any(|a| a == "--base-only");
    let m = if base_only {
        let comp = qlm_block::model::composition_features(&ck)
            .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        if !comp.is_empty() {
            eprintln!(
                "qlm: --base-only: running the base model alone; the composition ({}) is not run",
                comp.join(", ")
            );
        }
        Model::from_checkpoint_base_only(&ck)
    } else {
        Model::from_checkpoint(&ck)
    }
    .unwrap_or_else(|e| {
        let hint = if e.to_string().contains(qlm_block::model::COMPOSED_REFUSED) {
            "; the qlm command runs no composed session (use qlm.load(CKPT).session() in Python), \
             or pass --base-only to run its base model alone"
        } else {
            ""
        };
        fail(&format!("{path}: {e}{hint}"))
    });
    let text = qlm_block::spell::TextLayer::closed(ck.vocab.clone())
        .unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    Loaded { ck, m, text }
}

/// splitmix64: a small deterministic generator for reproducible sampling.
pub(crate) struct Rng(u64);
impl Rng {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(crate) fn value(args: &[String], f: &str) -> Option<String> {
    args.iter()
        .position(|a| a == f)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

pub fn main(args: &[String]) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    let Some(path) = args.get(1) else {
        fail("give a checkpoint directory: qlm block inspect CKPT")
    };
    let l = load(path, args);
    let num = |f: &str, d: usize| {
        value(args, f)
            .map(|v| {
                v.parse()
                    .unwrap_or_else(|_| fail(&format!("{f} takes a number")))
            })
            .unwrap_or(d)
    };
    match sub {
        "inspect" => {
            let c = |k: &str| {
                l.ck.config(k)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into())
            };
            println!("checkpoint  {}", l.ck.id);
            println!(
                "arm         {} (attention {}, memory {})",
                l.m.arm.name(),
                l.m.arm.attention,
                l.m.arm.memory
            );
            println!(
                "vocabulary  {} words + END; embedding width {}; state width {}",
                l.m.v,
                l.m.d(),
                l.m.width()
            );
            println!(
                "addressing  {} dims, read budget {}, bands {:?}",
                l.m.address.q1 - 1,
                l.m.top,
                l.m.address.bands
            );
            println!("attention   {}", l.m.attention.to_json());
            for r in &l.m.roles {
                println!(
                    "role        {} ({} HMM states projected to {} columns, scale {:.4e})",
                    r.kind.name(),
                    r.states(),
                    r.dim,
                    r.scl
                );
            }
            if let Some(s) = &l.m.story {
                let p = s.params;
                println!(
                    "story       {}: {} classes, trigger {} and signed {} table entries; cache {:.4}/{:.4}, trigger {:.4}, signed {:.4}, in-sentence {:.4}",
                    s.status,
                    s.classes.count(),
                    s.trigger.nnz(),
                    s.signed.nnz(),
                    p.cache_content,
                    p.cache_stop,
                    p.trigger,
                    p.signed,
                    p.in_sentence
                );
            }
            if let Some(mem) = &l.m.memory {
                println!(
                    "memory      semantics v{}, {} keys (max {}), retrieval {} nearest, tau {:.4e}",
                    mem.semantics,
                    mem.len(),
                    c("kmem"),
                    mem.soft,
                    mem.tau
                );
            }
            let params: usize =
                l.ck.arrays
                    .iter()
                    .filter(|(k, _)| k.as_str() != "a_map")
                    .map(|(_, a)| a.data.len())
                    .sum();
            println!("parameters  {params} (f64)");
            let m = &l.ck.manifest;
            println!(
                "data        {} training sentences; train {}",
                m["data"]["train_sentences"],
                m["data"]["train_sha256"].as_str().unwrap_or("-")
            );
            println!(
                "provenance  {} at research {}",
                m["provenance"]["producer"].as_str().unwrap_or("-"),
                m["provenance"]["research_revision"]["commit"]
                    .as_str()
                    .unwrap_or("-")
            );
        }
        "predict" => {
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a prefix: qlm block predict CKPT \"once upon a\"")
            };
            let prefix = ids(&l, text);
            let mut s =
                Session::new(&l.m, Policy::Threshold, prefix.len()).unwrap_or_else(|e| fail(&e));
            prefix.iter().for_each(|&t| {
                s.push(t);
            });
            let (z, route) = s.next_logits();
            let lp = s.next_log_probs();
            let mut order: Vec<usize> = (0..lp.len()).collect();
            order.sort_by(|&a, &b| lp[b].partial_cmp(&lp[a]).unwrap().then(a.cmp(&b)));
            println!(
                "after \"{}\":",
                prefix
                    .iter()
                    .map(|&t| word(&l, t))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            if !route.is_empty() {
                let reads: Vec<String> = route
                    .iter()
                    .map(|r| {
                        format!(
                            "{} ({:.3})",
                            word(&l, qlm_block::node_token(&prefix, r.node, l.m.start())),
                            r.weight
                        )
                    })
                    .collect();
                println!("  reads    {}", reads.join(", "));
            }
            let _ = z;
            for &i in order.iter().take(num("--top", 10)) {
                println!("  {:>6.2}%  {}", 100.0 * lp[i].exp(), word(&l, i));
            }
        }
        "explain" => {
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a prefix: qlm block explain CKPT \"the girl named\"")
            };
            let attend = value(args, "--attend").map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|_| fail("--attend takes a 1-based position"))
            });
            explain(&l, &ids(&l, text), num("--top", 5), attend);
        }
        "probe" => {
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a prefix: qlm block probe CKPT \"the girl named\" --arm A2 --node 3")
            };
            let arm = value(args, "--arm").unwrap_or_else(|| "A0".into());
            let node = value(args, "--node").map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|_| fail("--node takes a 0-based position"))
            });
            probe(&l, &ids(&l, text), &arm, node);
        }
        "trace" => {
            let Some(text) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a sentence: qlm block trace CKPT \"a girl named lily saw a cat .\"")
            };
            let mut seq = ids(&l, text);
            seq.push(l.m.end());
            let tr =
                l.m.execute(&seq, &Policy::Threshold, Mode::Inspect)
                    .provenance
                    .unwrap();
            let mut total = 0.0;
            for t in 0..seq.len() {
                let bits = -tr.logp[t] / std::f64::consts::LN_2;
                total += bits;
                let reads: Vec<String> = tr.routes[t]
                    .iter()
                    .map(|r| {
                        format!(
                            "{}:{:.3}",
                            word(&l, qlm_block::node_token(&seq, r.node, l.m.start())),
                            r.weight
                        )
                    })
                    .collect();
                let mem = tr.act[t]
                    .as_ref()
                    .map(|a| format!(" keys {:?}", a.keys))
                    .unwrap_or_default();
                println!(
                    "{:>3}  {:<12} {:>6.2} bits  reads [{}]{}",
                    t,
                    word(&l, seq[t]),
                    bits,
                    reads.join(" "),
                    mem
                );
            }
            println!(
                "     {:.3} bits per word over {} tokens",
                total / seq.len() as f64,
                seq.len()
            );
        }
        "generate" => {
            let mut rng = Rng(num("--seed", 42) as u64);
            let prompt = value(args, "--prompt")
                .map(|p| ids(&l, &p))
                .unwrap_or_default();
            for _ in 0..num("--samples", 5) {
                let mut s =
                    Session::new(&l.m, Policy::Threshold, prompt.len().max(num("--max", 40)))
                        .unwrap_or_else(|e| fail(&e));
                prompt.iter().for_each(|&t| {
                    s.push(t);
                });
                while s.tokens().len() < num("--max", 40) {
                    let t = s.sample(rng.next());
                    if t == l.m.end() {
                        break;
                    }
                    s.push(t);
                }
                println!(
                    "{}",
                    s.tokens()
                        .iter()
                        .map(|&t| word(&l, t))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        "score" => {
            // sentences, one per line (prepared text; END is appended to each), scored in
            // order on one thread; per-token log2 costs at full precision with --tokens;
            // --session scores by incremental execution (one token appended at a time)
            let Some(file) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a file of sentences: qlm block score CKPT FILE [--tokens OUT]")
            };
            let text =
                std::fs::read_to_string(file).unwrap_or_else(|e| fail(&format!("{file}: {e}")));
            let mut out = value(args, "--tokens").map(|p| {
                std::io::BufWriter::new(
                    std::fs::File::create(&p).unwrap_or_else(|e| fail(&format!("{p}: {e}"))),
                )
            });
            let (mut bits, mut n, mut sents) = (0.0f64, 0usize, 0usize);
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let mut seq = ids(&l, line);
                seq.push(l.m.end());
                let lp = if args.iter().any(|a| a == "--session") {
                    let mut s = Session::new(&l.m, Policy::Threshold, seq.len())
                        .unwrap_or_else(|e| fail(&e));
                    seq.iter().map(|&t| s.push(t)).collect()
                } else {
                    l.m.execute(&seq, &Policy::Threshold, Mode::Fast).logp
                };
                for x in &lp {
                    let b = -x / std::f64::consts::LN_2;
                    bits += b;
                    if let Some(o) = out.as_mut() {
                        use std::io::Write;
                        writeln!(o, "{b:.17e}").unwrap();
                    }
                }
                n += lp.len();
                sents += 1;
            }
            if sents == 0 {
                fail(&format!("{file} has no sentences"));
            }
            println!(
                "{sents} sentences, {n} tokens (END included): {:.6} bits per token",
                bits / n as f64
            );
        }
        "bench" => {
            // sentences sampled from the model itself (no corpus needed), then scored
            let mut rng = Rng(num("--seed", 1) as u64);
            let n = num("--sentences", 500);
            let t0 = Instant::now();
            let mut seqs = Vec::with_capacity(n);
            let mut steps = 0usize;
            for _ in 0..n {
                let mut s = Session::new(&l.m, Policy::Threshold, 40).unwrap_or_else(|e| fail(&e));
                loop {
                    let t = s.sample(rng.next());
                    steps += 1;
                    if t == l.m.end() || s.tokens().len() >= 40 {
                        let mut q = s.tokens().to_vec();
                        q.push(l.m.end());
                        seqs.push(q);
                        break;
                    }
                    s.push(t);
                }
            }
            let gen_s = t0.elapsed().as_secs_f64();
            let tokens: usize = seqs.iter().map(Vec::len).sum();
            let t1 = Instant::now();
            let e = l.m.evaluate(&seqs, &Policy::Threshold);
            let ev_s = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let fast: f64 = seqs
                .iter()
                .map(|q| {
                    l.m.execute(q, &Policy::Threshold, Mode::Fast)
                        .logp
                        .iter()
                        .sum::<f64>()
                })
                .sum();
            let fa_s = t2.elapsed().as_secs_f64();
            assert!(
                (fast + e.nats).abs() <= 1e-9 * e.nats.abs(),
                "fast mode and evaluation disagree"
            );
            println!("generation (incremental session, one thread): {steps} steps in {gen_s:.2} s = {:.0} steps/s", steps as f64 / gen_s);
            println!("scoring, Fast mode (one thread):              {tokens} tokens in {fa_s:.2} s = {:.0} tokens/s", tokens as f64 / fa_s);
            println!("evaluation (parallel, Inspect without logits):  {tokens} tokens in {ev_s:.2} s = {:.0} tokens/s", tokens as f64 / ev_s);
            println!(
                "self-generated text scored at {:.3} bits per word",
                e.bits()
            );
        }
        _ => fail("subcommands: inspect, predict, explain, probe, trace, score, generate, bench"),
    }
}
