//! `qlm`: run, fit and inspect Q-LM models from the command line.
mod acquire;
mod block;
mod fit;
mod interrupt;
mod options;
mod pull;
mod run;
mod source;

use std::process::exit;

const USAGE: &str = "\
qlm: local Rust model execution and acquisition
  qlm rpc MODEL --max-tokens N                 JSON-RPC 2.0 over stdio
  qlm serve --model MODEL --port PORT --max-tokens N   loopback HTTP
  qlm acquire CORPUS OUT LEDGER CREATED MAX_DOCS MAX_TOKENS MAX_PATHS MAX_TRIALS MAX_RULES MAX_POSITIONS MAX_SYMBOLS MAX_BYTES
  qlm fit REQUEST OUT PROGRESS CREATED        fit a base model, recount one (\"parent\"), or fit a composed read
                                              over one (\"task\": reuse_read, clause_read or selected_read);
                                              REQUEST --plan: check the sources only
  qlm source-check MAX_BYTES                  UTF-8 round trip

A saved model, named as PATH for its newest revision or as PATH@REVISION:
  qlm block <inspect|predict|explain|probe|trace|generate|score|bench> MODEL ...
      Its base model, sentence by sentence (see crates/qlm-cli/src/block).
  qlm story <score|generate> MODEL ... --max-tokens N
      The base model over whole stories, with its story memory (crates/qlm-cli/src/block/story.rs).
  qlm run MODEL [FILE] [--max-tokens N]
      The whole model answering requests, one JSON object per line, from the saved model
      alone (crates/qlm-cli/src/run.rs).
  qlm pull <name> [--dir DIR] [--registry URL-OR-FILE]
      Download a published checkpoint (checkpoints.json), check the archive's sha256, unpack it
      into DIR (default ./<name>) and verify every file and the checkpoint id (src/pull.rs).
  qlm --version";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    match args.first().map(String::as_str) {
        Some("block") => block::main(&args[1..]),
        Some("story") => block::story::main(&args[1..]),
        Some("acquire") => acquire::main(&args[1..]),
        Some("fit") => fit::main(&args[1..]),
        Some("rpc" | "serve") => qlm_server::start(&args).unwrap_or_else(|e| fail(&e)),
        Some("run") => run::main(&args[1..]),
        Some("source-check") => source::main(&args[1..]),
        Some("pull") => pull::main(&args[1..]),
        Some("--version") | Some("-V") => println!("qlm {}", env!("CARGO_PKG_VERSION")),
        _ => {
            println!("{USAGE}");
            if !args.is_empty() && !flag("--help") && !flag("-h") {
                exit(2);
            }
        }
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("qlm: {msg}");
    exit(2)
}
