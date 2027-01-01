# Public Rust API

`qlm_api::lexical::Model` is the lexical model. It is built into every QLM build and selected explicitly; it shares no graph with the default learner. Call `fit` with ordered strings, then `open` with the returned pin. Pass a cancellation callback to long operations. `append` and `set_span` require the current parent and return a new pin. `compare` measures both pinned revisions on the same complete stories, using negative bits for paired qualification. Use `score_ladder` with a fixed seed and a bounded panel to compare [read-only scoring controls](lexical-qualification.md). See the [executable snapshot example](../crates/qlm-api/examples/tokenization.rs) and [tokenization guide](tokenization.md). The Python and network protocols continue to expose the default learner.

## Default Foundation

Applications depend on `qlm-api`. Only that facade calls Foundation. CLI, HTTP, stdio RPC and the installed Python wheel use the same Runner. A prepared Runner owns a selected revision. Reopening reconstructs its disposable state from Knotrail through Foundation. Use one mutable handle per execution stream.

[Run this example](../crates/qlm-api/examples/quickstart.rs) with `cargo run --locked --release -p qlm-api --example quickstart -- MODEL_PATH` using a saved lesson model.

```rust
use qlm_api::{Limits, Runner};
use serde_json::json;
fn main() -> Result<(), String> {
    let limits = Limits {
        max_stories: 10000,
        max_tokens: 3000000,
        max_steps: 32,
        max_evidence: 32,
    };
    let path = std::env::args().nth(1).ok_or("model path required")?;
    let mut model = Runner::open(&path, limits)?;
    let params = json!({"prompt":"Jo has a","steps":5,"seed":7,
                        "evidence_offset":0,"evidence_limit":4});
    let out = model.execute("model.run", params, &|| false)?;
    println!("{}", out["result"]["continuation"]);
    Ok(())
}
```

Use `Runner::train(path, limits, params, stop)` to create a model and `publish` for explicit edits. Training and append take `stories`, an array of UTF-8 strings. Authority takes `enabled`. Supply a cooperative cancellation closure. A commit already accepted by Foundation is durable. No automatic retry or graph editing occurs in adapters. The typed `predict` method returns Foundation's complete Prediction. Use `execute` for an instrumented public response with `result` and optional `telemetry`.

| Read method | Parameters | Result |
|---|---|---|
| model.info | Empty object | Schema, engine, version, limits, capabilities, pin, vocabulary pin, counts, authority and policy |
| model.run | prompt, steps, optional seed, evidence_offset, evidence_limit | Ordered forms, mass, ranked IDs, initial row_pin, steps, stop, continuation, evidence and model pin |
| model.evaluate | stories, optional suite | Position rows, metrics, ordered population digest, vocabulary pin and report fingerprint |
| model.evaluate | Embedded suite ID in suite, optional case_id | Frozen prompt report with verdicts, row pins, coverage and fixture identity |
| benchmark.catalogue | Empty object | Definitions, manifest provenance and eligibility |
| model.evaluate | External suite ID, fixture as original JSONL text, optional case_id | Greedy answer-prefix results, reasons and coverage |
| benchmark.compare | left and right inner reports, fixture for single external cases | Paired target rows with right minus left bits and both scores, or paired case verdicts |
| benchmark.position | report, ordered stories, story, line, slot, offset, limit | Checked prefix, original separator, target, credits, row pin and prediction |
| experiment.evidence | previous_pin, prompt, outcome, limit | Distributions, policies, competing evidence and match completeness across revisions |
| model.learning | Empty object | Extension search counts, qualified extensions and policy |
| model.resources | Empty object | Selected pin and current repository head, database and pack lengths |
| benchmark.curve | points with report and learning for each pin | Matched adjacent gains, losses and transitions across 2–32 training sizes |
| experiment.turn | history, prompt, max_tokens, optional seed, limit | Opaque UTF-8 record and SHA-256 |
| experiment.verify | Original record and sha256 | Exact replay or refusal |
| experiment.step | receipt, zero-based index, offset and limit | Verified pre-draw prefix, original draw and initial prediction for that prefix |
| experiment.compare | Original record and sha256 | Another pinned run on identical context with recorded baseline checks |
| observation.verify | telemetry and input excluding capture | Exact result digest and deterministic observation verification |

Evaluation rows are grouped by story and contain line, within-line position, outcome ID and a tuple of bits and top-1/5/10 fractional credits. Unknowns count in loss and receive zero accuracy credit. Never treat equal credit as equal winning IDs. Paired reports require matching engine, version, protocol, vocabulary, population and eligible coordinates. Fingerprints detect accidental changes and do not authenticate a sender.

Complete text supplies the exact prompt to the learner with no earlier turns. Chat uses the [literal transcript framing](cli.md). Workbench and CLI clients supply history explicitly. The first prediction row belongs to the original context. A generated step stores the row pin before its draw. The continuation excludes the prompt, the first separator and any unknown stop. A trailing newline can therefore change the active context even when the visible words match.

A turn record binds literal context, request, limits, version, model, row, evidence page and draws. Store its original string. Cross-revision comparison uses a recorded baseline. First verify that baseline on the source pin. A replay reuses the original seed and budget. Expanding a draw requires exact row-pin agreement. Edited contexts need a new turn.

[CLI examples](cli.md) · [Telemetry](telemetry.md) · [Python](python.md)

See the [embedded panel contract](cli.md#embedded-panels) for protocol names and denominators. Compare two unmodified inner results, keeping the report fingerprints. The digest detects accidental edits. It does not authenticate a producer. Replay against the original model to verify an untrusted result.

## Prediction evidence

Check `capabilities.evidence_version` on model info. Version 2 returns `evidence.total` as the count of all matches for paging. The same number appears as `matched` and equals `admitted + excluded`. Each item has a Boolean `admitted`. Stage counts `historical` and `local` are matches before allocation. See [inspection](inspection.md) for a reproducible example.

See [Wave 2 investigation and learning costs](runtime-wave2.md) for pinned positions, paired evidence, acquisition measurements and external diagnostics.

## Lexical recovery

In the Rust `lexical` interface, `Model::probe_span` publishes two revisions. An interrupted probe can leave its withdrawal in force. After a successful publication a later error reports the last published pin. Use `Model::open_head(path, cancel)` to open the observed head, check `pin()` and `withdrawals()`, and restore only the intended key via `Model::set_span` with that pin. Cancelled callers should supply a fresh cancellation predicate for recovery. Never guess the current revision from the starting pin. Append preserves withdrawals by key.

`Model::sources` lists the five word and prompt sources with their stated evidence. `Model::set_sources` permits or withdraws them by name. `Model::open` builds the predictor from the pinned declarations and takes the stored evidence as stated. It reads the repository on demand and checks what it reads. `verify` checks the whole repository. `Model::verify(path, pin, cancel)` refits the pinned stories under the pinned rule and refuses any difference. Call it wherever evidence must equal its observations. `Model::rule()` returns the parameters the revision declares. Refusals are the typed `foundation2::Error`.

`Model::set_spans(path, pin, changes, cancel)` accepts 1 through 65,536 unique `(&[u8], bool)` changes in one revision. False withdraws and true restores. Each recorded key must change standing. An invalid, stale or duplicate request fails as a unit. A restoration leaves the local contribution screen in effect.

`Evidence.passes_screen` reports the local check, while `contributes` includes withdrawal state. The ladder reports `passing_screen` counts. Historical qualification studies retain their original measurement names. See [limits and evidence](lexical-qualification.md).
