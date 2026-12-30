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
//! runs its base model alone and says so on stderr.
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

use crate::options::{Arguments, Declared};
use qlm_block::saved::{find, name_of, parts, provenance::BASE, Provenance};
use qlm_block::spell::TextLayer;
use qlm_block::{Mode, Model, Policy, Session};
use report::{explain, probe};
use std::time::Instant;
use text::{ids, word};

const BASE_ONLY: &str = "--base-only";
const SUBCOMMANDS: &str =
    "subcommands: inspect, predict, explain, probe, trace, score, generate, bench";

/// What a subcommand takes after its name: the checkpoint, and at most one text or file.
fn declared(sub: &str) -> Option<Declared> {
    let (places, valued, switches): (_, &[_], &[_]) = match sub {
        "inspect" => (1, &[], &[BASE_ONLY]),
        "predict" => (2, &["--top"], &[BASE_ONLY]),
        "explain" => (2, &["--top", "--attend"], &[BASE_ONLY]),
        "probe" => (2, &["--arm", "--node"], &[BASE_ONLY]),
        "trace" => (2, &[], &[BASE_ONLY]),
        "generate" => (
            1,
            &["--prompt", "--seed", "--samples", "--max"],
            &[BASE_ONLY],
        ),
        "score" => (2, &["--tokens"], &["--session", BASE_ONLY]),
        "bench" => (1, &["--sentences", "--seed"], &[BASE_ONLY]),
        _ => return None,
    };
    Some(Declared {
        valued,
        switches,
        places,
    })
}

pub(crate) fn fail(msg: &str) -> ! {
    eprintln!("qlm: {msg}");
    std::process::exit(2)
}

pub(crate) struct Loaded {
    m: Model,
    provenance: Provenance,
    /// The engine's text layer over the model's vocabulary (closed: `<unk>` for unknown words).
    text: TextLayer,
}

/// Open the model. These commands run the base model only (no composed session), so a model with parts above its base is
/// refused unless `--base-only` is given, which says on stderr that they are not run.
pub(crate) fn load(place: &str, args: &Arguments) -> Loaded {
    let refuse = |e: &dyn std::fmt::Display| -> ! { fail(&format!("{place}: {e}")) };
    let opened = find(place).unwrap_or_else(|e| refuse(&e));
    let above = parts(&opened.sections);
    if !above.is_empty() {
        let above = above.into_iter().collect::<Vec<_>>().join(", ");
        if !args.has(BASE_ONLY) {
            refuse(&format!(
                "it is composed of a base model and {above}, and this command runs only a base model. Use qlm run, or \
                 pass {BASE_ONLY}"
            ));
        }
        eprintln!("qlm: {BASE_ONLY}: running the base model alone; {above} not run");
    }
    let text = TextLayer::closed(opened.words.clone()).unwrap_or_else(|e| refuse(&e));
    Loaded {
        m: opened.model,
        provenance: opened.provenance,
        text,
    }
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

pub fn main(args: &[String]) {
    let (sub, rest) = args.split_first().unwrap_or_else(|| fail(SUBCOMMANDS));
    let declared = declared(sub).unwrap_or_else(|| fail(SUBCOMMANDS));
    let args = declared.read(rest).unwrap_or_else(|e| fail(&e));
    let Some(path) = args.place(0) else {
        fail("give a checkpoint directory: qlm block inspect CKPT")
    };
    let l = load(path, &args);
    let num = |f: &str, d: usize| args.number(f).unwrap_or_else(|e| fail(&e)).unwrap_or(d);
    match sub.as_str() {
        "inspect" => {
            println!("checkpoint  {}", l.m.id);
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
            if let Some(mem) = &l.m.memory {
                println!(
                    "memory      semantics v{}, {} keys, retrieval {} nearest, tau {:.4e}",
                    mem.semantics,
                    mem.len(),
                    mem.soft,
                    mem.tau
                );
            }
            println!("made by     {}", l.provenance.entry_point);
            println!("engine      {}", l.provenance.engine_revision);
            for source in l
                .provenance
                .records
                .get(BASE)
                .iter()
                .flat_map(|r| &r.sources)
            {
                println!("source      {} {}", name_of(&source.sha256), source.path);
            }
        }
        "predict" => {
            let Some(text) = args.place(1) else {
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
            let Some(text) = args.place(1) else {
                fail("give a prefix: qlm block explain CKPT \"the girl named\"")
            };
            let attend = args.value("--attend").map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|_| fail("--attend takes a 1-based position"))
            });
            explain(&l, &ids(&l, text), num("--top", 5), attend);
        }
        "probe" => {
            let Some(text) = args.place(1) else {
                fail("give a prefix: qlm block probe CKPT \"the girl named\" --arm A2 --node 3")
            };
            let arm = args.value("--arm").unwrap_or("A0");
            let node = args.value("--node").map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|_| fail("--node takes a 0-based position"))
            });
            probe(&l, &ids(&l, text), arm, node);
        }
        "trace" => {
            let Some(text) = args.place(1) else {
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
            let prompt = args
                .value("--prompt")
                .map(|p| ids(&l, p))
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
            let Some(file) = args.place(1) else {
                fail("give a file of sentences: qlm block score CKPT FILE [--tokens OUT]")
            };
            let text =
                std::fs::read_to_string(file).unwrap_or_else(|e| fail(&format!("{file}: {e}")));
            let mut out = args.value("--tokens").map(|p| {
                std::io::BufWriter::new(
                    std::fs::File::create(p).unwrap_or_else(|e| fail(&format!("{p}: {e}"))),
                )
            });
            let (mut bits, mut n, mut sents) = (0.0f64, 0usize, 0usize);
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let mut seq = ids(&l, line);
                seq.push(l.m.end());
                let lp = if args.has("--session") {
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
                        let mut q = s.tokens();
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
        _ => fail(SUBCOMMANDS),
    }
}
