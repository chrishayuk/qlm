# Cumulative acquisition on a native checkpoint

The experiment concerns **capability acquisition and transformation**. The model library is the shared content-addressed program store. Composition places its capabilities on the working graph. The bounded term search in qlm-synth learns a program by exact agreement with typed examples. Existing operations come only from the parent. Calls use qlm_program::exec and the normal checkpoint loader validates content identities and dependencies. There is no new text address, selector or gate. This tests program composition independently of selecting a program from language.

## Run the development control

Use an existing native checkpoint and a fresh directory. The shell driver uses jq to create synthetic input data and compare reports. All model computation runs in Rust.

```sh
cargo build --release --locked -p qlm-cli
sh bench/acquisition/cumulative.sh target/release/qlm "$parent" "$parent_id" "$out"
```

Each stage runs `qlm fit REQUEST OUT PROGRESS CREATED`. The request has `task` equal to `capability`, a parent path and exact parent_id, and a search object following the [term search schema](../../crates/qlm-synth/src/json.rs). The search requires terms, explicit inputs, one output and no external memory. Supply the limits in plan, terms and each example. The maximum example step budget is the acquired operation's fixed execution limit. The fit refuses external program libraries, staged or wall-clock search, invalid input and unsuccessful searches. Cancellation stops before writing. The report includes the parent, a digest of the parsed search request, counts, work, capability ID and referenced program IDs. Keep the request for replay.

The first fit offers two primitives. The second offers none. It can succeed on the supplied examples only by calling an earlier operation. See the [native integration test](../../crates/qlm-block/tests/native_write.rs) for deterministic re-fit, bound exhaustion, parent validation, retention and reload. The second program must reference the first. Never infer a learned language binding from a typed call.

## Evidence on 22 December 2026

A single release binary with SHA-256 `fd9f3d2ba91fc1bae81bb6edb5cf02e51f8cf225c7b272ff265929104fcddcda` took parent `d551bac50c11cc6148c335a0dbe4ad9f513e04fd1d3abc6f7113d68b30231a45` through both synthetic fits. The first program, `c7d3d30f`, took 6 expansions and 28 steps. The second, `c97c9cf5`, took 6 expansions and 58 steps. Its two calls to the first pass the first result into the second call. For the script's one prompt the full next-token log probability row and generated IDs were equal after each fit. Model and composition identities changed. Token and evidence handles shifted by one and two respectively as capability nodes were added. Handles are local to a session.

This is a functional test. It does not establish uniqueness, correctness outside the examples, automatic invocation, unrestricted language retention, or an answer to an unseen multi-sentence question. The language experiment must freeze the engine before stage A, train each subsequent stage on the preceding checkpoint, repeat every earlier evaluation, keep independent holdouts, and reserve the complete composition structure from fitting. The public demonstration is already known and cannot serve as the blind test.
