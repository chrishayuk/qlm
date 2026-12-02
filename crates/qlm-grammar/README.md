# qlm-grammar

Q-LM's grammar-induction experiments (QLM-001 to QLM-005) on the language of Colmerauer's
Q-systems grammar (1970): learners given only sentences (n-gram with Kneser-Ney smoothing,
k-tails, prefix, substitution, grammar families), judged against the historical reconstruction
(`chrishayuk/q-systems`).

Moved from the experimentation repository `q-lm` (commit 0aeb3c9), where the results and
protocols remain (`docs/results-qlm004.md`, `docs/qlm005-plan.md`). The binary was `qlm`; it is
now `qlm-grammar` (the engine's `qlm` command is a different program).

```sh
cargo build --release -p qlm-grammar
./target/release/qlm-grammar data DIR      # the corpus split, subsets, deeper test, vocabulary
./target/release/qlm-grammar report DIR    # every model, as a table
./target/release/qlm-grammar em DIR 10000  # inside-outside, round by round
./target/release/qlm-grammar mdl DIR 10000 # pruning by expected rule count
```

Open item: `src/main.rs` (1,618 lines) should be split by command.
