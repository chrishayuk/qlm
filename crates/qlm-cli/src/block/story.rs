//! `qlm story ...`: a block checkpoint run over whole stories, with its story memory.
//!
//! ```text
//! qlm story score    CKPT FILE --max-tokens N [--tokens OUT] [--session]
//! qlm story generate CKPT --max-tokens N [--prompt "first sentence . | second sentence ."]
//!                         [--sentences 3] [--max 40] [--seed 42] [--samples 5]
//! ```
//!
//! `score` reads stories as prepared text: one sentence per line (END is appended to each), a
//! blank line between stories; it prints bits per token, and with `--tokens` every token's log2
//! cost. The full path runs each sentence whole; `--session` appends one token at a time (equal
//! bit for bit). `generate` appends the prompt's sentences (separated by `|`, unscored), then
//! samples `--sentences` more, each up to `--max` words, with seeded inverse-CDF sampling.
//! `--max-tokens` bounds every story (END included); a checkpoint without story memory runs
//! each sentence with the block's own distribution.

use super::text::{ids, word};
use super::{fail, load, value, Rng};
use qlm_block::{score_story, Policy, StoryLimits, StorySession};
use std::io::Write;

pub fn main(args: &[String]) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    let Some(path) = args.get(1) else {
        fail("give a checkpoint directory: qlm story score CKPT FILE --max-tokens N")
    };
    let l = load(path, args);
    let num = |f: &str, d: Option<usize>| -> usize {
        match value(args, f) {
            Some(v) => v
                .parse()
                .unwrap_or_else(|_| fail(&format!("{f} takes a number"))),
            None => d.unwrap_or_else(|| fail(&format!("give {f} (no default)"))),
        }
    };
    let limits = StoryLimits {
        max_tokens: num("--max-tokens", None),
    };
    let memory = if l.m.story.is_some() {
        "with story memory"
    } else {
        "no story memory: sentence by sentence"
    };
    match sub {
        "score" => {
            let Some(file) = args.get(2).filter(|t| !t.starts_with("--")) else {
                fail("give a file of stories: qlm story score CKPT FILE --max-tokens N")
            };
            let text =
                std::fs::read_to_string(file).unwrap_or_else(|e| fail(&format!("{file}: {e}")));
            let mut stories: Vec<Vec<Vec<usize>>> = vec![Vec::new()];
            for line in text.lines() {
                if line.trim().is_empty() {
                    if !stories.last().unwrap().is_empty() {
                        stories.push(Vec::new());
                    }
                    continue;
                }
                let mut s = ids(&l, line);
                s.push(l.m.end());
                stories.last_mut().unwrap().push(s);
            }
            stories.retain(|s| !s.is_empty());
            let mut out = value(args, "--tokens").map(|p| {
                std::io::BufWriter::new(
                    std::fs::File::create(&p).unwrap_or_else(|e| fail(&format!("{p}: {e}"))),
                )
            });
            let session = args.iter().any(|a| a == "--session");
            let (mut bits, mut n) = (0.0f64, 0usize);
            for st in &stories {
                let lp: Vec<f64> = if session {
                    let mut s = StorySession::new(&l.m, Policy::Threshold, limits).unwrap();
                    st.iter()
                        .flatten()
                        .map(|&t| s.push(t).unwrap_or_else(|e| fail(&e.to_string())))
                        .collect()
                } else {
                    score_story(&l.m, st, &Policy::Threshold, limits)
                        .unwrap_or_else(|e| fail(&e.to_string()))
                };
                for x in &lp {
                    let b = -x / std::f64::consts::LN_2;
                    bits += b;
                    if let Some(o) = out.as_mut() {
                        writeln!(o, "{b:?}").unwrap();
                    }
                }
                n += lp.len();
            }
            println!(
                "{} stories, {n} tokens (END included), {memory}: {:.6} bits per token",
                stories.len(),
                bits / n.max(1) as f64
            );
        }
        "generate" => {
            let mut rng = Rng(num("--seed", Some(42)) as u64);
            let prompt: Vec<Vec<usize>> = value(args, "--prompt")
                .map(|p| {
                    p.split('|')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| ids(&l, s))
                        .collect()
                })
                .unwrap_or_default();
            let (sentences, cap) = (num("--sentences", Some(3)), num("--max", Some(40)));
            println!("({memory})");
            for _ in 0..num("--samples", Some(5)) {
                let mut s = StorySession::new(&l.m, Policy::Threshold, limits).unwrap();
                for sent in &prompt {
                    for &t in sent.iter().chain([l.m.end()].iter()) {
                        s.push_unscored(t).unwrap_or_else(|e| fail(&e.to_string()));
                    }
                }
                let mut gen: Vec<Vec<usize>> = Vec::new();
                'story: for _ in 0..sentences {
                    let mut cur = Vec::new();
                    while cur.len() < cap {
                        let t = s.sample(rng.next());
                        if s.push(t).is_err() {
                            gen.push(cur);
                            break 'story; // the story's token limit
                        }
                        if t == l.m.end() {
                            break;
                        }
                        cur.push(t);
                    }
                    if cur.len() == cap && s.push(l.m.end()).is_err() {
                        gen.push(cur);
                        break;
                    }
                    gen.push(cur);
                }
                let txt: Vec<String> = gen
                    .iter()
                    .map(|g| g.iter().map(|&t| word(&l, t)).collect::<Vec<_>>().join(" "))
                    .collect();
                println!("{}", txt.join(" | "));
            }
        }
        _ => fail("subcommands: score, generate (qlm story score CKPT FILE --max-tokens N)"),
    }
}
