# QLM Workbench for macOS

This engineering preview lets you chat with QLM checkpoints and examine what each prediction read. No language model is published for it. It ships with a small built-in test model only, so you need a checkpoint you fit yourself to chat with a model of your own.

## Install

On a Mac with Apple silicon and macOS 14 or later:

```sh
curl -fsSL https://github.com/chrishayuk/qlm/releases/download/workbench-v0.2.0/install.sh | bash
```

The script is the one published with that [release](https://github.com/chrishayuk/qlm/releases), and it installs that release in `~/Applications`. First it checks that the download is intact and is this release's: it compares it with the SHA-256 published in the same release and verifies the app's ad-hoc signature. These checks do not show who made it. Set `QLM_WORKBENCH_VERSION=0.2.0` for a particular release, `QLM_WORKBENCH_DIR` for another folder, or `QLM_WORKBENCH_OPEN=1` to open it afterwards. The app is ad-hoc signed, not notarised. It ships with the small [built-in test model](testmodel.md) only: choose your own checkpoints under **Models**, or connect to an engine you run with `qlm serve`.

To publish a release, set `CFBundleShortVersionString` in `Info.plist` and the version in the install command above to the new version (`release.sh` refuses a mismatch), merge, and the owner pushes the tag `workbench-vVERSION` on that `main` commit. Only the owner pushes release tags. The workflow refuses a tag whose commit is not on `main`. The [release workflow](../../.github/workflows/workbench-release.yml) builds the engine revision pinned in `preview.json`, builds and checks the app with `release.sh`, and publishes the zip, `install.sh` and their SHA-256 files with [these notes](RELEASE.md). It does not change the engine's `v*` releases.

## Chat and the engine

Every reply comes from the bundled engine, or from one you start yourself on this Mac. Chat talks to it only through the engine's HTTP API, `qlm serve` ([LOCAL-API](../../docs/LOCAL-API.md)). Under **Settings → Engine** choose one of:

* **Start its own engine** (the default). At launch the app starts its bundled engine on port `11435` with the checkpoint chosen for Chat. If none has been chosen, it serves the newest checkpoint in the remembered Models folder, and otherwise the built-in test model. A chosen checkpoint that has gone is reported, never replaced. Choose it on the **Models** page (sidebar or top bar) with **Serve in Chat**, which restarts only Chat's engine. The app stops its engine when it quits, also when it is sent a quit signal (`kill`, logout). After a crash, the next launch checks the process ID, executable path and kernel start time before each cleanup signal. It discards old PID-only records. If an older engine still owns the port, quit that engine or choose a different port. An engine on the port that the app did not start is reported, not used: connect to it as a running engine instead.
* **Connect to a running engine** at an address on this Mac: `127.0.0.1`, `localhost` or `::1`. Any other address is refused before a prompt is sent, because the engine does not yet authenticate clients (#299, item 3). For an engine on another Mac, open an SSH tunnel on the same port, for example `ssh -N -L 11435:127.0.0.1:11435 HOST`, and use `http://127.0.0.1:11435`. An engine of another revision is accepted, and a note under the conversation says so while it is served.

A chat remembers which checkpoint produced its saved replies. When Chat serves a different one, a note names both: replaying or sending then makes a new run on the served checkpoint. Chats saved before this record say that their model is not recorded.

Each message is sent with the earlier turns as one text, and the reply runs to the first END, up to 40 tokens. The composer names the served model and the engine's address. The first word's probability and its reads come from the engine's row. A reply whose first word is END shows a grey 〈end〉 capsule with its probability: the model ended the reply, which is a model output. An application error (an engine that cannot be reached, refuses or fails) is a red banner headed "Workbench error · not a model output". **Stop** cancels the current request.

Open **Explore tokens** below a live reply and choose a token. Workbench shows the top five predictions, input IDs, graph reads and any links you can remove on a fresh graph. The first token uses the original response. For later tokens, **↻ Prefix replay** means Rust read the earlier output as input. The prompt IDs, continuation IDs and vocabulary must match. Even then, the original generated graph can differ. Use **Models** for session evidence. A saved reply needs replay before inspection. A server that omits vocabulary and has no local labels can show IDs only.

The built-in test model is the small occurrence checkpoint. It is served when no other checkpoint has been chosen, and the build checks use it.

## Reading END

A prompt like `hi` can produce `〈end〉` as the first token. That is the model's choice, shown under the reply: "The model chose END". An application error, such as an engine that cannot be reached, is shown separately, in red above the composer. The app keeps the selected ID and probability and never retries with a different model.

## Talk to a local checkpoint

Open **Models** from the sidebar or beside Chat and Inspect: it is the one place to choose a checkpoint. Choose a trusted folder once. Workbench remembers it and lists every checkpoint up to three levels below it, newest manifest first, each with **Serve in Chat** and **Inspect token by token**. It looks again every ten seconds while the page is open, so a finished run appears without a rebuild. A file beside a checkpoint named `NAME.note.txt` is shown as plain text, up to 4096 bytes. Workbench never acts on it. Loading has its own limit of 180 seconds and shows the seconds passed. A request to a loaded checkpoint still has 15. If the engine refuses a checkpoint, the page quotes its reason and says when the checkpoint probably needs a different engine version. The current checkpoint and its turns stay until the next one has loaded.

A checkpoint is a directory containing `manifest.json`, `vocab.txt` and the arrays. The page shows its checkpoint ID and the engine, configuration and population hashes recorded in the manifest. The **Fit** line names each stage whose `converged` flag appears in the manifest's provenance, such as `model.readout NOT CONVERGED`. If the readout has no flag of its own it says so, even when another stage converged. These are the checkpoint's own statements. Workbench does not verify them.

A checkpoint in a format the bundled engine does not know is refused. That needs a new preview built on a newer engine. Only the bundled Rust worker executes. It must accept the checkpoint and report the expected engine, API, checkpoint ID, limit, generation and position evidence. The packaged model still needs to pass its build checks. No checkpoint is downloaded or substituted. Verify the displayed identity against the model supplier's record.

The page is temporary. Loading another checkpoint, unloading or going back discards its turns. Saved conversations stay separate.

* Use **Add context** for a zero-token request. Use **Generate** for 1–64 tokens. The page holds up to 128 turns and 64 MiB of displayed evidence and distributions. Each request is subject to the worker and input limits below.
* With history enabled, the next input follows the preceding prompt and decoded response, separated by newlines. Empty responses add no text. The complete transcript grows with each turn. Workbench refuses a prompt over 4096 UTF-8 bytes, including separators. The Rust context limit can refuse a shorter prompt. Clear turns to start again. The **Input** tab shows that exact text and the IDs Rust encoded. The **Output** tab shows the generated IDs and the five most probable first predictions, END included. Rust opens, verifies and closes a document on each turn. This is transcript replay. It cannot preserve a live edited graph or the generated-versus-observed distinction across turns. Workbench tracks this exception under [DB-40](../../docs/architecture/status.md#lost-identity-register).
* The **Reads** tab lists every generated token with the probability the model gave it. Choose one to see the leading outcomes at that point and which earlier words the prediction used, with the weights the engine reported. Words carry their graph node, so two uses of one name stay apart. Reads the engine did not report for that prediction are listed as not available, and so are steps it ran without itemising. Exact memory is looked up by word sequence, so it has no occurrences to show.
* **Remove link** appears only for a link the engine lists as editable: a path of an occurrence read, or the last use of a word in a reuse read. Rust repeats the turn on a fresh graph, removes that link and returns the new distribution. Workbench first requires the original distribution to be reproduced exactly, then shows both probabilities for the leading outcomes and the reply without the link. The saved turn is unchanged. Copy, block and story reads have no removable link in this engine. The engine returns probabilities only for the first token after an input. For a later token, Workbench gives Rust the same words as input and shows the probabilities only if the token IDs, the rest of the reply and the evidence all match the original. Otherwise it says "not available". The first word of a new sentence is always such a token, because the encoder adds no END after the last sentence of an input.
* Clear turns and disable history to compare independent prompts. Different prompts can collapse to the same IDs. Check the warning, output IDs, first distribution and evidence before drawing conclusions about identity.
* **Cold reload** stops the worker, checks the checkpoint again, then replays each original request. A mismatch is reported. The comparison covers canonical JSON answers excluding checked transport settings, including reads, graph evidence, token IDs, text and first distributions.
* The unknown count reports occurrences of the checkpoint's literal `<unk>` ID. A model without that marker has no such measurement. Spelling, dynamically bound symbols and the availability of output labels need separate tests. END is a stop token. It does not demonstrate a correct answer or an intentional abstention.
* **Next word** is the most likely word by default. **Sampled** asks the engine to draw each word instead, with the temperature and seed shown, among the 40 most likely. Workbench supplies the random numbers from the seed and never chooses a word. The same input, temperature and seed give the same reply, and the replay check applies as before. Each sampled turn records its settings.
* **Stop after** sets how many ENDs the engine generates before it stops, using its own `ends` setting. The default is one. Rust puts END between the sentences of an input but not after the last one, so a message that ends in a full stop is often answered with END alone. Workbench says so in one line and shows every END where it happened. With two, the model closes that sentence and writes another.

## Building a local preview

Use macOS 14 or later with Xcode and Rust installed. Supply the qualified native checkpoint locally, or use the 32 KB [built-in test model](testmodel.md) in `testmodel/`, the only weights in the repository, which `release.sh` uses. Build the worker at the revision in [preview.json](preview.json) so that the compiled revision matches the build record. From the repository root, with `QLM_NATIVE_MODEL` set to an absolute checkpoint directory, run

```sh
engine=$(plutil -extract engine raw -o - apps/workbench/preview.json)
source_dir=$(mktemp -d)/engine
git worktree add --detach "$source_dir" "$engine"
(cd "$source_dir" && cargo build --locked --release -p qlm-cli)
QLM_NATIVE_CLI="$source_dir/target/release/qlm" \
  QLM_NATIVE_MODEL="$QLM_NATIVE_MODEL" apps/workbench/build.sh
```

The preview pins main at `ae6a160a`. On that revision `del4-native-1` and the built-in test model give the same tokens, text and probabilities as on the previous pin `41217b03`, for five prompts each. On `41217b03` `del4-native-1` gave the same tokens and probabilities as on `e324a565`, the engine of the final app of 21 December, with only graph node numbers different. The last line of a successful build gives the path to an ad hoc signed application in a fresh directory under `target`. The build leaves installed applications alone. The preview has a separate bundle ID, experiment type and history under `~/Library/Application Support/QLM Workbench Stable Preview/`.

Use a trusted local compiler and worker. The build checks the engine revision, checkpoint ID and manifest digest, then records the packaged worker digest in the signed bundle. This detects subsequent changes. The build does not independently authenticate the supplied executable.

## Smoke check a private checkpoint

Use the build directory containing `ServerChecks` as `stage`. This starts the bundled engine on a temporary loopback port with isolated settings, checks the served checkpoint ID, sends one eight-token Chat request and verifies that the first token has inspection data. It leaves the installed app and model selection alone.

```sh
perl -e 'alarm 240; exec @ARGV' "$stage/ServerChecks" \
  "$stage/QLM Workbench Stable Preview.app/Contents/MacOS/qlm" \
  --checkpoint "$folder" "Once upon a time"
```

## What the checks cover

[Worker.swift](Worker.swift) keeps a local [Rust worker](../../docs/LOCAL-API.md) loaded over standard I/O. It checks the protocol, capabilities, pins and request IDs. The client presents the engine's selected ID, decoded text, distribution and witnesses. It maps display positions back to graph handles before requesting an edit. The transport allows 15 seconds and 16 MiB per response. The UI caps input at 4096 UTF-8 bytes. The engine can refuse shorter inputs under its own limits.

The build runs [NativeChecks.swift](NativeChecks.swift) against the packaged engine and model. It compares the CLI and RPC paths for a greeting and two relational prefixes. The relational checks run with and without a removed link, using a fixed sampling draw on edited requests. It also checks restoration on a fresh request and a veto. This covers the decoded fields consumed by the app. It does not qualify the full benchmark population or test the graphical interface.

[FaultChecks.swift](FaultChecks.swift) replaces the engine with a scripted worker. It checks that stale, incomplete, empty and late responses are refused, that a timeout says so, that stopping ends a request in flight and that the worker restarts afterwards. It needs no model, so hosted CI runs it too.

## Scope and retirement

This version takes the Swift interface from the later native preview and retains the delivery history and graph views. It replaces the generated source patches, per-request shell invocation and Swift answer selection. Neither historical Python scoring nor the older distance-based removal protocol ships here. The two original development trees remain separate archival inputs.

The saved notebook stays bound to one checkpoint until cross-profile replay is independently verified. Benchmark scoring, multi-model comparisons and legacy profiles are unavailable. Only engine-qualified runs count as evidence. This build does not establish DEL4 Stable.

To check an external UTF-8 prompt list, use the build output directory containing both the app and `NativeChecks`. Each line is also sent directly to the packaged CLI for comparison.

```sh
perl -e 'alarm 180; exec @ARGV' "$stage/NativeChecks" \
  "$stage/QLM Workbench Stable Preview.app/Contents/MacOS/qlm" "$prompts"
```

### Local session controls

The build also checks loading the bundled checkpoint through the local path, observation, generation, dynamic END, input limits, CLI parity and cold restart. To exercise another compatible checkpoint, supply the pretraining fixture directory as a separate argument.

```sh
perl -e 'alarm 600; exec @ARGV' "$stage/NativeChecks" \
  "$stage/QLM Workbench Stable Preview.app/Contents/MacOS/qlm" \
  --local "$checkpoint" "$fixtures"
```

The external directory contains three UTF-8 files. `chat.tsv` has consecutive session IDs, input and expected answer. A dash marks context only and `<abstain>` marks an unanswerable question. Only input and earlier decoded replies enter a request. Exact text comparison trims boundary whitespace and uses an eight-token budget. `lexical.txt` holds adjacent independent prompt pairs with a three-token budget. Both suites compare the CLI with session opens and a cold repeat. `controls.tsv` holds task, space-separated label set, raw text and formatted text with escaped newlines. Coverage probes use zero generation and no gold answers. Distinct single-ID labels measure representability only. Keep these synthetic diagnostics separate from supervised evaluations.

N1-A can use this same loader once its fitted checkpoint and reference identity are available. Preflight corpus counts do not establish checkpoint compatibility.
