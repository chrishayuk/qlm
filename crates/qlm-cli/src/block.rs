//! `qlm block ...`: the embedding-native block (FBLOCK) from an immutable checkpoint.
//!
//! ```text
//! qlm block inspect  CKPT
//! qlm block predict  CKPT "once upon a time" [--top 10]
//! qlm block explain  CKPT "the girl named" [--top 5]
//! qlm block probe    CKPT "the girl named lily ... named" --arm A0|A1|A2|A3a|A3b [--node J]
//! qlm block trace    CKPT "a girl named lily saw a cat ."
//! qlm block generate CKPT [--prompt "the dog"] [--seed 42] [--samples 5] [--max 40]
//! qlm block score    CKPT FILE [--tokens OUT] [--session]
//! qlm block bench    CKPT [--sentences 500] [--seed 1]
//! ```
//!
//! Text is normalised as the training data was (`q-lm/tools/ts_prep.py`): lowercase; tokens are
//! runs of letters, runs of digits, or single other characters; words outside the vocabulary
//! become `<unk>`. The model is sentence-level: a prefix is the start of one sentence.

use qlm_block::{Mode, Model, Policy, Session};
use qlm_format::Checkpoint;
use std::time::Instant;

fn fail(msg: &str) -> ! {
    eprintln!("qlm block: {msg}");
    std::process::exit(2)
}

struct Loaded {
    ck: Checkpoint,
    m: Model,
    index: std::collections::HashMap<String, usize>,
}

fn load(path: &str) -> Loaded {
    let ck = Checkpoint::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let m = Model::from_checkpoint(&ck).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let index = ck
        .vocab
        .iter()
        .enumerate()
        .map(|(i, w)| (w.clone(), i))
        .collect();
    Loaded { ck, m, index }
}

/// ts_prep's normalisation: lowercase; [a-z]+ | [0-9]+ | one other non-space character. The
/// literal `<unk>`, which ts_prep writes for out-of-vocabulary words, stays one token, so prepared
/// text (such as the dev split) round-trips.
pub fn tokenize(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for (i, part) in lower.split("<unk>").enumerate() {
        if i > 0 {
            out.push("<unk>".to_string());
        }
        tokenize_plain(part, &mut out);
    }
    out
}

fn tokenize_plain(text: &str, out: &mut Vec<String>) {
    let mut cur = String::new();
    let mut kind = 0u8; // 1 letters, 2 digits
    for c in text.chars() {
        let k = if c.is_ascii_lowercase() {
            1
        } else if c.is_ascii_digit() {
            2
        } else {
            0
        };
        if k != 0 && k == kind {
            cur.push(c);
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        kind = k;
        if k != 0 {
            cur.push(c);
        } else if !c.is_whitespace() {
            out.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

fn ids(l: &Loaded, text: &str) -> Vec<usize> {
    let unk = l.index.get("<unk>").copied();
    tokenize(text)
        .iter()
        .map(|w| {
            l.index.get(w).copied().or(unk).unwrap_or_else(|| {
                fail(&format!(
                    "{w:?} is not in the vocabulary (and it has no <unk>)"
                ))
            })
        })
        .collect()
}

fn word(l: &Loaded, i: usize) -> &str {
    if i == l.m.start() {
        "START"
    } else if i == l.m.end() {
        "END"
    } else {
        &l.ck.vocab[i]
    }
}

/// splitmix64: a small deterministic generator for reproducible sampling.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn value(args: &[String], f: &str) -> Option<String> {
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
    let l = load(path);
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
            if let Some(r) = &l.m.role {
                println!(
                    "role        {} ({} HMM states projected to {} columns, scale {:.4e})",
                    r.kind.name(),
                    r.hmm.k,
                    r.dim,
                    r.scl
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
            let mut s = Session::new(&l.m, Policy::Threshold).unwrap();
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
            explain(&l, &ids(&l, text), num("--top", 5));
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
                let mut s = Session::new(&l.m, Policy::Threshold).unwrap();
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
                    let mut s = Session::new(&l.m, Policy::Threshold).unwrap();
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
                let mut s = Session::new(&l.m, Policy::Threshold).unwrap();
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

/// A distance band as the distances it covers: bands [1, 3, 7] are "1", "2-3", "4-7", "8+".
fn band_name(l: &Loaded, b: usize) -> String {
    let e = l.m.address.bands;
    if b == 3 {
        return format!("{}+", e[2] + 1);
    }
    let lo = if b == 0 { 1 } else { e[b - 1] + 1 };
    if lo == e[b] {
        format!("{lo}")
    } else {
        format!("{lo}-{}", e[b])
    }
}

/// Print every stage of one next-word prediction ([`qlm_block::Model::explain`]).
fn explain(l: &Loaded, prefix: &[usize], k: usize) {
    let m = &l.m;
    let e = m.explain(prefix).unwrap_or_else(|err| fail(&err));
    println!(
        "prefix   {}",
        prefix
            .iter()
            .map(|&x| word(l, x))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "query    {} (the current word), predicting word {}",
        word(l, e.query),
        e.t + 1
    );

    // 1. where to look
    if !m.arm.attention {
        println!("\nwhere to look   this checkpoint has no attention");
    } else if e.candidates.is_empty() {
        println!("\nwhere to look   no earlier word to read yet");
    } else {
        println!(
            "\nwhere to look   score = content + distance + by-query; weight = the engine's {}",
            m.attention.to_json()["weighting"]
                .as_str()
                .unwrap_or("weighting")
        );
        println!(
            "  {:>3}  {:<12} {:>4} {:>5}  {:>8} {:>9} {:>9} {:>8}  {:>7}",
            "pos", "word", "dist", "band", "content", "distance", "by-query", "score", "weight"
        );
        for c in &e.candidates {
            println!(
                "  {:>3}  {:<12} {:>4} {:>5}  {:>+8.3} {:>+9.3} {:>+9.3} {:>+8.3}  {:>6.1}% {}",
                c.node + 1,
                word(l, c.token),
                c.dist,
                band_name(l, c.band),
                c.content,
                c.distance,
                c.by_query,
                c.score,
                100.0 * c.weight,
                "#".repeat((c.weight * 40.0).round() as usize)
            );
        }
        println!(
            "  {} candidates; effective reads {:.2} (entropy {:.2} bits)",
            e.candidates.len(),
            e.effective_reads,
            e.entropy_bits
        );
    }

    // 2. what it reads
    let near = e.nearest_to_read(m, 6);
    if !near.is_empty() {
        let rn = e.read.iter().map(|a| a * a).sum::<f64>().sqrt();
        println!("\nwhat it reads   the weighted blend of those words' vectors (length {rn:.3})");
        println!(
            "  closest words to the blend (cosine): {}",
            near.iter()
                .map(|&(w, c)| format!("{} {c:.2}", word(l, w)))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // 3. how it is used, and the prediction with the read removed (recomputed)
    let (p, p0) = (e.probs(), e.probs_without_read());
    println!("\nnext word       logit = current word + read + bias");
    println!(
        "  {:<12} {:>7}  {:>8} {:>8} {:>8}  {:>12}",
        "word", "p", "current", "read", "bias", "without read"
    );
    for c in qlm_block::explain::top(&p, k) {
        let [zc, zr, zb] = e.contributions(m, c);
        println!(
            "  {:<12} {:>6.2}%  {:>+8.3} {:>+8.3} {:>+8.3}  {:>11.2}%",
            word(l, c),
            100.0 * p[c],
            zc,
            zr,
            zb,
            100.0 * p0[c]
        );
    }
    println!(
        "  with the read removed (state recomputed with r = 0): {}",
        qlm_block::explain::top(&p0, k)
            .into_iter()
            .map(|c| format!("{} {:.2}%", word(l, c), 100.0 * p0[c]))
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// A diagnostic for QLM-NAME-RECALL-002: the next-word prediction with one stage changed, printed
/// for every class as tab-separated `word p current read bias`. Arms:
/// - `A0` the model as fitted (`Model::explain`);
/// - `A1` distance removed: band biases and query-dependent band offsets set to zero, content only;
/// - `A2` the route forced to weight 1 on `--node`, read through the engine's own `read`;
/// - `A3a` the read set to the value row of the token at `--node` (A2 must equal it exactly);
/// - `A3b` the read set to the readout's read-block column for that token, at that row's norm.
///
/// Only inputs to the existing stages change; the logits are the engine's readout.
fn probe(l: &Loaded, prefix: &[usize], arm: &str, node: Option<usize>) {
    let m = &l.m;
    if m.arm.memory || !m.arm.attention {
        fail("probe covers attention-only checkpoints (F1)");
    }
    let need_node = || {
        let j = node.unwrap_or_else(|| fail(&format!("{arm} needs --node")));
        if j + 1 >= prefix.len() {
            fail("--node must be an earlier word (before the current word)");
        }
        j
    };
    let d = m.d();
    let e = match arm {
        "A0" => m.explain(prefix).unwrap_or_else(|x| fail(&x)),
        "A1" => {
            let mut m1 = m.clone();
            m1.relevance.bb = [0.0; 4];
            m1.relevance.qb = None;
            m1.explain(prefix).unwrap_or_else(|x| fail(&x))
        }
        "A2" | "A3a" | "A3b" => {
            let j = need_node();
            let mut e = m.explain(prefix).unwrap_or_else(|x| fail(&x));
            let read = match arm {
                "A2" => qlm_block::read::read(
                    m.value_table(),
                    prefix,
                    &vec![qlm_block::Slot {
                        node: j,
                        weight: 1.0,
                    }],
                ),
                "A3a" => m.value_table().row(prefix[j]),
                _ => {
                    let tok = prefix[j];
                    let v1 = m.readout.v1;
                    let col: Vec<f64> = (0..d).map(|i| m.readout.w[(d + i) * v1 + tok]).collect();
                    let cn = col.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let en = m
                        .value_table()
                        .row(tok)
                        .iter()
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt();
                    col.iter().map(|x| x * en / cn.max(1e-300)).collect()
                }
            };
            let mut x = e.current.clone();
            x.extend_from_slice(&read);
            e.logits = m.readout.logits(&x, 1);
            e.read = read;
            for c in e.candidates.iter_mut() {
                c.weight = if c.node == j { 1.0 } else { 0.0 };
            }
            e
        }
        _ => fail("--arm is one of A0, A1, A2, A3a, A3b"),
    };
    let w_node = node
        .and_then(|j| e.candidates.iter().find(|c| c.node == j))
        .map(|c| c.weight);
    println!(
        "# arm {arm}; node {}; weight on node {}; checkpoint {}",
        node.map(|j| j.to_string()).unwrap_or("-".into()),
        w_node.map(|w| format!("{w:.6}")).unwrap_or("-".into()),
        l.ck.id
    );
    println!("word\tp\tcurrent\tread\tbias");
    let p = e.probs();
    for (c, pc) in p.iter().enumerate() {
        let [zc, zr, zb] = e.contributions(m, c);
        println!(
            "{}\t{:.9e}\t{:.9}\t{:.9}\t{:.9}",
            word(l, c),
            pc,
            zc,
            zr,
            zb
        );
    }
}

#[cfg(test)]
mod tests {
    use super::tokenize;

    #[test]
    fn tokenizes_like_ts_prep() {
        assert_eq!(
            tokenize("Lily's dog ran 22 miles!\"Wow\""),
            vec!["lily", "'", "s", "dog", "ran", "22", "miles", "!", "\"", "wow", "\""]
        );
        assert_eq!(tokenize("  a  b12c "), vec!["a", "b", "12", "c"]);
        assert!(tokenize("   ").is_empty());
        assert_eq!(
            tokenize("the <unk> ran.<UNK>"),
            vec!["the", "<unk>", "ran", ".", "<unk>"]
        );
    }
}
