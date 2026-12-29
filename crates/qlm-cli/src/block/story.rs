//! `qlm story ...`: a block checkpoint run over whole stories, sentence by sentence.
//!
//! ```text
//! qlm story score    CKPT FILE --max-tokens N [--tokens OUT]
//! qlm story generate CKPT --max-tokens N [--prompt "first sentence . | second sentence ."]
//!                         [--sentences 3] [--max 40] [--seed 42] [--samples 5]
//! ```
//!
//! `score` reads stories as prepared text: one sentence per line (END is appended to each), a
//! blank line between stories; it prints bits per token, and with `--tokens` every token's log2
//! cost; a story session appends one token at a time. `generate` appends the prompt's sentences (separated by `|`, unscored), then
//! samples `--sentences` more, each up to `--max` words, with seeded inverse-CDF sampling.
//! `--max-tokens` bounds every story (END included); each sentence has the block's own
//! distribution.

use super::text::{ids, word};
use super::{fail, load, Rng, BASE_ONLY};
use crate::options::Declared;
use qlm_block::{Policy, StoryLimits, StorySession};
use std::io::Write;

const MAX_TOKENS: &str = "--max-tokens";
const SUBCOMMANDS: &str = "subcommands: score, generate (qlm story score CKPT FILE --max-tokens N)";

fn declared(sub: &str) -> Option<Declared> {
    let (places, valued): (_, &[_]) = match sub {
        "score" => (2, &[MAX_TOKENS, "--tokens"]),
        "generate" => (
            1,
            &[
                MAX_TOKENS,
                "--prompt",
                "--sentences",
                "--max",
                "--seed",
                "--samples",
            ],
        ),
        _ => return None,
    };
    Some(Declared {
        valued,
        switches: &[BASE_ONLY],
        places,
    })
}

pub fn main(args: &[String]) {
    let (sub, rest) = args.split_first().unwrap_or_else(|| fail(SUBCOMMANDS));
    let declared = declared(sub).unwrap_or_else(|| fail(SUBCOMMANDS));
    let args = declared.read(rest).unwrap_or_else(|e| fail(&e));
    let Some(path) = args.place(0) else {
        fail("give a checkpoint directory: qlm story score CKPT FILE --max-tokens N")
    };
    let num = |f: &str, d: Option<usize>| -> usize {
        let given = args.number(f).unwrap_or_else(|e| fail(&e));
        given
            .or(d)
            .unwrap_or_else(|| fail(&format!("give {f} (no default)")))
    };
    let limits = StoryLimits {
        max_tokens: num(MAX_TOKENS, None),
    };
    let l = load(path, &args);
    match sub.as_str() {
        "score" => {
            let Some(file) = args.place(1) else {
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
            let mut out = args.value("--tokens").map(|p| {
                std::io::BufWriter::new(
                    std::fs::File::create(p).unwrap_or_else(|e| fail(&format!("{p}: {e}"))),
                )
            });
            let (mut bits, mut n) = (0.0f64, 0usize);
            for st in &stories {
                let mut s = StorySession::new(&l.m, Policy::Threshold, limits).unwrap();
                let lp: Vec<f64> = st
                    .iter()
                    .flatten()
                    .map(|&t| s.push(t).unwrap_or_else(|e| fail(&e.to_string())))
                    .collect();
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
                "{} stories, {n} tokens (END included): {:.6} bits per token",
                stories.len(),
                bits / n.max(1) as f64
            );
        }
        "generate" => {
            let mut rng = Rng(num("--seed", Some(42)) as u64);
            let prompt: Vec<Vec<usize>> = args
                .value("--prompt")
                .map(|p| {
                    p.split('|')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| ids(&l, s))
                        .collect()
                })
                .unwrap_or_default();
            let (sentences, cap) = (num("--sentences", Some(3)), num("--max", Some(40)));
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
        _ => fail(SUBCOMMANDS),
    }
}
