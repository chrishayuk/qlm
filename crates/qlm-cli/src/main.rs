//! `qlm`: Q-LM's working graph from the command line, with the WG-001 (w, w) model built in.
//!
//! **`trace` and `lift` are historical demonstrations** (the closed WG-001 experiment and its counted lift
//! table, built into the binary). They are not the delivered QLM model and not its inference: a checkpoint's
//! model runs through `qlm run`, `qlm story` and `qlm block`.
//!
//! ```text
//! qlm trace "a girl named lily saw a cat ." --read after
//! qlm trace "a girl named lily saw a cat ." --read word --passes
//! qlm lift . named
//! ```
//!
//! `trace` reads the text into a graph (a sentence end after `.`, `!` or `?`), runs the operation
//! at every position as in scoring, and prints what the last pass finds, how strongly, what it
//! reads and what the graph then predicts. `--passes` prints every pass. `lift` prints the counted
//! lift for a query word and an earlier word. No neural network and no gradients are involved:
//! the lift table was counted (`qlm_wgraph::count_lift`), and everything else is the graph.
mod acquire;
mod block;
mod fit;
mod fit_clauses;
mod fit_reuse;
mod interrupt;
mod pull;
mod run;
mod source;

use indexmap::IndexMap;
use qlm_wgraph::{Graph, LiftTable, Op, PassTrace, Predict, ValueKind};
use serde_json::Value as Json;
use std::process::exit;

/// WG-001's (w, w) model: see data/NOTICE.md (TinyStories, CDLA-Sharing-1.0).
const MODEL: &str = include_str!("../data/wg001-ww.json");
const MAX_WORDS: usize = 256;

pub struct Model {
    pub vocab: Vec<String>,
    pub index: IndexMap<String, i64>,
    pub classes: Vec<i64>,
    pub p_uni: Vec<f64>,
    pub end: i64,
    pub lift: LiftTable,
    pub stories: u64,
}

pub fn model() -> Model {
    let m: Json = serde_json::from_str(MODEL).expect("the built-in model is valid JSON");
    let vocab: Vec<String> = m["vocab"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut index: IndexMap<String, i64> = vocab
        .iter()
        .enumerate()
        .filter(|(_, w)| !w.is_empty())
        .map(|(i, w)| (w.clone(), i as i64))
        .collect();
    let end = m["end"].as_i64().unwrap();
    index.insert("END".into(), end);
    let classes = m["classes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let p_uni = m["p_uni"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let mut lift = LiftTable::default();
    for e in m["lift"].as_array().unwrap() {
        let e = e.as_array().unwrap();
        lift.map.insert(
            (e[0].as_i64().unwrap(), e[1].as_i64().unwrap()),
            e[2].as_f64().unwrap(),
        );
    }
    let stories = m["data"]["lift_stories"].as_u64().unwrap_or(0);
    Model {
        vocab,
        index,
        classes,
        p_uni,
        end,
        lift,
        stories,
    }
}

impl Model {
    pub fn word(&self, t: i64) -> String {
        if t == self.end {
            "END".into()
        } else {
            self.vocab.get(t as usize).cloned().unwrap_or_default()
        }
    }
    /// Lower-cased words to tokens; a sentence end follows `.`, `!` and `?`.
    pub fn tokens(&self, text: &str) -> Result<Vec<i64>, String> {
        let lower = text.to_lowercase();
        let words: Vec<&str> = lower.split_whitespace().collect();
        if words.len() < 2 || words.len() > MAX_WORDS {
            return Err(format!("give between 2 and {MAX_WORDS} words, separated by spaces (punctuation too: \"cat .\")"));
        }
        let mut toks = Vec::new();
        for w in words {
            toks.push(*self.index.get(w).ok_or_else(|| {
                format!("{w:?} is not in the model's vocabulary (lower-case TinyStories words)")
            })?);
            if matches!(w, "." | "!" | "?") {
                toks.push(self.end);
            }
        }
        Ok(toks)
    }
}

pub struct Trace {
    pub tokens: Vec<i64>,
    pub passes: Vec<PassTrace>,
    /// The next-word prediction after the last pass, most likely first.
    pub top: Vec<(i64, f64)>,
}

/// Runs (w, w) with the given read at every position, as in scoring, and keeps every pass.
pub fn trace(m: &Model, text: &str, read: ValueKind) -> Result<Trace, String> {
    let tokens = m.tokens(text)?;
    let mut g = Graph::new(
        &[Op::new("w", "w", read)],
        vec![m.lift.clone()],
        m.classes.clone(),
        m.end,
        false,
        Predict::Identity,
    );
    g.tracing = true;
    for (t, &tok) in tokens.iter().enumerate() {
        if t >= 1 {
            g.run();
        }
        g.add(tok);
    }
    let mut passes = g.take_trace();
    let dist = g.dist(&m.p_uni);
    passes.extend(g.take_trace());
    let mut top: Vec<(i64, f64)> = dist.explicit.iter().map(|(&y, &p)| (y, p)).collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    Ok(Trace {
        tokens,
        passes,
        top,
    })
}

const USAGE: &str = "\
qlm: local Rust model execution and acquisition
  qlm rpc CKPT --max-tokens N                 JSON-RPC 2.0 over stdio
  qlm serve --model CKPT --port PORT --max-tokens N   loopback HTTP
  qlm acquire CORPUS OUT LEDGER CREATED MAX_DOCS MAX_TOKENS MAX_PATHS MAX_TRIALS MAX_RULES MAX_POSITIONS MAX_SYMBOLS MAX_BYTES
  qlm fit REQUEST OUT PROGRESS CREATED        fit a base model (REQUEST --plan: check the sources only)
  qlm source-check MAX_BYTES                  UTF-8 round trip

Historical demonstrations (the closed WG-001 experiment; not the delivered QLM model or its inference):
  qlm trace \"<text>\" [--read word|after] [--passes]
      Read the text into a graph, one node per word (a sentence end after . ! ?), and run the
      operation at every word. Prints what the last pass finds, its strength, what it reads, and
      the prediction for the next word. --read after reads the word that came after the found
      node (default: the word itself). --passes prints every pass.
  qlm lift <word> <earlier-word>
      The counted lift: at <word>, how much more often than usual the word that followed an earlier
      <earlier-word> was the next word. \".\" and END both mean a sentence end.

A checkpoint's model (current inference):
  qlm block <inspect|predict|explain|probe|trace|generate|score|bench> CKPT ...
      An embedding-native block checkpoint, sentence by sentence (see crates/qlm-cli/src/block).
  qlm story <score|generate> CKPT ... --max-tokens N
      The same checkpoint over whole stories, with its story memory (crates/qlm-cli/src/block/story.rs).
  qlm run CKPT [FILE] [--max-tokens N]
      A checkpoint's whole model answering requests, one JSON object per line, from the checkpoint
      alone (crates/qlm-cli/src/run.rs).
  qlm pull <name> [--dir DIR] [--registry URL-OR-FILE]
      Download a published checkpoint (checkpoints.json), check the archive's sha256, unpack it
      into DIR (default ./<name>) and verify every file and the checkpoint id (src/pull.rs).
  qlm --version";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let value = |f: &str| {
        args.iter()
            .position(|a| a == f)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    match args.first().map(String::as_str) {
        Some("block") => block::main(&args[1..]),
        Some("story") => block::story::main(&args[1..]),
        Some("acquire") => acquire::main(&args[1..]),
        Some("fit") => fit::main(&args[1..]),
        Some("fit-clauses") => fit_clauses::main(&args[1..]),
        Some("fit-reuse") => fit_reuse::main(fit_reuse::Read::Reuse, &args[1..]),
        Some("fit-new-words") => fit_reuse::main(fit_reuse::Read::NewWords, &args[1..]),
        Some("rpc" | "serve") => qlm_server::start(&args).unwrap_or_else(|e| fail(&e)),
        Some("run") => run::main(&args[1..]),
        Some("source-check") => source::main(&args[1..]),
        Some("pull") => pull::main(&args[1..]),
        Some("trace") => {
            let Some(text) = args.get(1).filter(|t| !t.starts_with("--")) else {
                fail("give the text: qlm trace \"a girl named lily saw a cat .\"")
            };
            let read = match value("--read").as_deref() {
                None | Some("word") => ValueKind::Word,
                Some("after") => ValueKind::Successor,
                Some(other) => fail(&format!("--read takes word or after, not {other:?}")),
            };
            let m = model();
            let t = trace(&m, text, read).unwrap_or_else(|e| fail(&e));
            print_trace(&m, &t, read, flag("--passes"));
        }
        Some("lift") => {
            let (Some(q), Some(k)) = (args.get(1), args.get(2)) else {
                fail("give two words: qlm lift . named")
            };
            let m = model();
            let id = |w: &str| {
                let w = if w == "." {
                    "END".to_string()
                } else {
                    w.to_lowercase()
                };
                m.index
                    .get(&w)
                    .copied()
                    .unwrap_or_else(|| fail(&format!("{w:?} is not in the model's vocabulary")))
            };
            let (qi, ki) = (id(q), id(k));
            let at = if qi == m.end {
                "a sentence end".to_string()
            } else {
                format!("\"{}\"", m.word(qi))
            };
            match m.lift.map.get(&(qi, ki)) {
                Some(l) => {
                    println!("lift({}, {}) = {:.3}", m.word(qi), m.word(ki), l);
                    println!("At {at}, the word that followed an earlier \"{}\" was the next word {:.2} times as often as usual,", m.word(ki), l);
                    println!("counted over {} stories. It scores {:.3} (lift minus one) when it is found.", m.stories, l - 1.0);
                }
                None => println!(
                    "lift({}, {}): not in the table. Counted over {} stories, the pair was no better than usual, so it is never found.",
                    m.word(qi), m.word(ki), m.stories
                ),
            }
        }
        Some("--version") | Some("-V") => println!("qlm {}", env!("CARGO_PKG_VERSION")),
        _ => {
            println!("{USAGE}");
            if !args.is_empty() && !flag("--help") && !flag("-h") {
                exit(2);
            }
        }
    }
}

/// The digest that names this program in the checkpoints it writes.
fn engine_digest() -> Result<String, String> {
    let program = std::env::current_exe().and_then(std::fs::read);
    program
        .map(|bytes| qlm_format::sha256_hex(&bytes))
        .map_err(|e| e.to_string())
}

fn fail(msg: &str) -> ! {
    eprintln!("qlm: {msg}");
    exit(2)
}

fn print_trace(m: &Model, t: &Trace, read: ValueKind, all: bool) {
    let words: Vec<String> = t.tokens.iter().map(|&x| m.word(x)).collect();
    println!("graph   {} nodes: {}", words.len(), words.join(" "));
    let shown: Vec<&PassTrace> = if all {
        t.passes.iter().collect()
    } else {
        t.passes.last().into_iter().collect()
    };
    for p in shown {
        println!();
        println!(
            "pass at node {} ({}), predicting the next word",
            p.node, words[p.node]
        );
        if p.matches.is_empty() {
            println!("  finds     nothing better than usual");
            continue;
        }
        for &(n, s) in &p.matches {
            let l = m.lift.get(t.tokens[p.node], t.tokens[n]).unwrap_or(1.0);
            println!(
                "  finds     node {n} {:<10} lift {l:.3}  score {s:.3}",
                words[n]
            );
        }
        println!(
            "  strength  {:.3} / ({:.3} + 1) = {:.3}",
            p.total, p.total, p.strength
        );
        let what = if matches!(read, ValueKind::Successor) {
            "the word after"
        } else {
            "the word at"
        };
        for &(n, x, w) in &p.read {
            println!(
                "  reads     {:<10} {what} node {n}, weight {w:.3}",
                m.word(x)
            );
        }
    }
    println!();
    let top: Vec<String> = t
        .top
        .iter()
        .take(3)
        .map(|&(y, p)| format!("{} {:.1}%", m.word(y), 100.0 * p))
        .collect();
    println!("predicts  {}", top.join("   "));
}
