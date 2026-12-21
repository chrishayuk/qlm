# QLM Workbench for macOS

This engineering preview lets you examine a prediction from the native occurrence checkpoint. Each message starts a fresh document. Chat history is for inspection and replay. The model predicts one token per message.

Choose **Try example** to fill an empty draft, then send the prefix.

> Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the

Open **Playground**, select a supporting link under **Remove link**, and inspect the changed distribution. **Restore links** returns to the original frame. This is a temporary intervention. The saved reply stays intact. The graph shows matching paths only. Diagram indices belong to this prompt. The evidence text includes engine node handles.

## Reading END and comparing prefixes

The pinned model is a graph experiment. A prompt like `hi` can produce `〈end〉` as the first token. The app explains this result when the live engine frame is available. Replay a saved conversation to recover its evidence. The app keeps the selected ID and probability and never retries with a different model.

Open **Benchmarks** and paste one independent prefix per line. For example, try `hi` and the example above on separate lines. **Run prefixes** shows the checkpoint, revision, token IDs, probabilities and number of first-token ENDs. On the pinned build these two prefixes give one END and one `apple`. The denominator counts completed predictions. A stop or error leaves partial results visible. Editing the input or leaving the view discards the diagnostic.

The input accepts 1–128 nonblank lines of up to 4096 UTF-8 bytes each, with a total limit of 524544 bytes. Duplicate lines and surrounding spaces are preserved. An embedded newline starts another trial. Blank lines are skipped.

This diagnostic measures stopping frequency. Accuracy requires expected answers and a defined scoring rule. A candidate-choice test can succeed even when unrestricted generation ends immediately. Matching a historical run only demonstrates repeatability. The separate 0.7 text profiles and legacy LT scorer remain outside the native preview.

## Building a local preview

Use macOS 14 or later with Xcode and Rust installed. Supply the qualified native checkpoint locally. The repository contains no weights. Build the worker at the revision in [preview.json](preview.json) so that the compiled revision matches the build record. From the repository root, with `QLM_NATIVE_MODEL` set to an absolute checkpoint directory, run

```sh
engine=$(plutil -extract engine raw -o - apps/workbench/preview.json)
source_dir=$(mktemp -d)/engine
git worktree add --detach "$source_dir" "$engine"
(cd "$source_dir" && cargo build --locked --release -p qlm-cli)
QLM_NATIVE_CLI="$source_dir/target/release/qlm" \
  QLM_NATIVE_MODEL="$QLM_NATIVE_MODEL" apps/workbench/build.sh
```

The preview pins the engine merge of #269 at `f3ae288b`. The last line of a successful build gives the path to an ad hoc signed application in a fresh directory under `target`. The build leaves installed applications alone. The preview has a separate bundle ID, experiment type and history under `~/Library/Application Support/QLM Workbench Stable Preview/`.

Use a trusted local compiler and worker. The build checks the engine revision, checkpoint ID and manifest digest, then records the packaged worker digest in the signed bundle. This detects subsequent changes. The build does not independently authenticate the supplied executable.

## What the checks cover

[Worker.swift](Worker.swift) keeps a local [Rust worker](../../docs/LOCAL-API.md) loaded over standard I/O. It checks the protocol, capabilities, pins and request IDs. The client presents the engine's selected ID, decoded text, distribution and witnesses. It maps display positions back to graph handles before requesting an edit. The transport allows 15 seconds and 16 MiB per response. The UI caps input at 4096 UTF-8 bytes. The engine can refuse shorter inputs under its own limits.

The build runs [NativeChecks.swift](NativeChecks.swift) against the packaged engine and model. It compares the CLI and RPC paths for a greeting and two relational prefixes. The relational checks run with and without a removed link, using a fixed sampling draw on edited requests. It also checks restoration on a fresh request and a veto. This covers the decoded fields consumed by the app. It does not qualify the full benchmark population or test the graphical interface.

## Scope and retirement

This version takes the Swift interface from the later native preview and retains the delivery history and graph views. It replaces the generated source patches, per-request shell invocation and Swift answer selection. Neither historical Python scoring nor the older distance-based removal protocol ships here. The two original development trees remain separate archival inputs.

Workbench owns the single-checkpoint restriction until capability discovery and cross-profile parity are independently verified. Benchmark scoring, multi-model comparisons and legacy profiles are unavailable. Only engine-qualified runs count as evidence. This build does not establish DEL4 Stable.

To check an external UTF-8 prompt list, use the build output directory containing both the app and `NativeChecks`. Each line is also sent directly to the packaged CLI for comparison.

```sh
perl -e 'alarm 180; exec @ARGV' "$stage/NativeChecks" \
  "$stage/QLM Workbench Stable Preview.app/Contents/MacOS/qlm" "$prompts"
```
