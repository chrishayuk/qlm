# QLM native learner v0.1 • reproduction

Use the pinned QLM source, a fresh target, Rust 1.98, rustfmt, Bash and the locked Cargo dependencies. Python 3.12 drives the research fixtures and independent checks. Rust owns all model decisions. This experimental caller lives under bench. Nothing adds a crate, engine feature, required format or production entry point. All checkpoints in this experiment are disposable research products. Use new paths for new runs.

## Build and run a Rust-only acquisition

From a clean checkout at cbb764f45fb7bc209bee98c7359c495efc4abd17 with both supplied bench directories copied into its bench directory, run the following. The archive contains qlm-source.tar.gz for reading the entire pinned tree. Use an actual Git checkout to reproduce embedded revision metadata. The build is offline and requires a populated Cargo cache for Cargo.lock. If it is missing, use cargo fetch --locked with the appropriate access before building. The target name must be unique. Use the checkout root for PWD.

```sh
set -eu
export CARGO_TARGET_DIR="$PWD/target/native-run"
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=1
export CARGO_BUILD_JOBS=1 PYTHONDONTWRITEBYTECODE=1
bash bench/native-learner/build.sh
d=$(mktemp -d)
bash bench/native-learner/pilot.sh "$d/pilot"
bin="$CARGO_TARGET_DIR/release"
printf '%s\n' '{"prompt":"a novel word novel","max_tokens":0,"distribution":true}' | "$bin/qlm" run "$d/pilot/first"
```

The build links the example directly to the workspace Cargo artifacts. An ambiguous dependency set is an error. The CLI takes the empirical shell checkpoint, a projection checkpoint, a UTF-8 JSON file with a list of observations, an unused output directory, maximum tokens, action budget, maximum fresh nodes, aggregate expansion and work caps, an optional --replay=PATH and positional native checkpoints for structural reuse. See the exact pilot commands. The action budget includes one extra machine step for HALT when exported. Each observation has a prompt and a terminal answer. JSON null is END. An omitted answer requests a prediction from the rehearsal checkpoint on that very prompt. An answer outside the prompt is unsupported. A dash for the projection and an empty list produce the initial observation instrument as described in the report.

A search can return valid JSON with a null checkpoint and exit zero. Require a non-null id for an acquired program. Staged candidates have the suffix .unverified until the native check succeeds. Never deploy them. Each qualified fit stores the raw training input, stderr evidence, stdout search record and native sections. The ledger's logical experience.json source is the matching ARM.json, identified by digest. Trials use a fixed logical creation timestamp for deterministic replay. EntryPoint::ProgramExample is the existing native writer route. Section provenance identifies experimental/native-fit/0.1. Reruns with a different binary hash or engine stamp need semantic comparison.

## Reproduce the full study

```sh
out=$(mktemp -d)
python3 -B bench/native-learner/run.py "$out/qualification" train
python3 -B bench/native-learner/run.py "$out/qualification" test
python3 -B bench/native-audit/audit.py "$out" > "$out/summary.json"
python3 -B bench/native-audit/scaling.py "$out/qualification" "$out/scaling"
# Set prior to the supplied prior directory or to the Run 3 archive root.
python3 -B bench/native-learner/prose.py "$prior" > "$out/prose.jsonl"
python3 -B bench/native-audit/extras.py "$out/qualification" "$prior" "$out/checks"
```

The base study does not use Run 3 data. The last two commands need the prior corpus and READ tables only. See the qualification plan and EXTRA.md. For a read-only audit of the unpacked distribution run the commands below from the distribution root. No compilation or execution of stored models is required.

```sh
python3 -B bench/native-audit/audit.py . > /tmp/qlm-verified-$$.json
cmp /tmp/qlm-verified-$$.json summary.json
```

## Coordination and removal

I scoped this work against Engine's PR descriptions and Guardian's recorded assessments on #418, #424 and #426. The initial 0.7.8 worktree is a development reference. Primary evaluation uses the integrated #424 and #426. No public comment, owner decision or independent guardian clearance is implied. This experiment has no production edits or new shared interfaces.

Engine should decide whether DB-41 warrants a shared acquisition entry point. NativeModel::of_checkpoint is crate-private and replace_native refuses occurrence sections. The current example follows the empirical base layout in bench/compose/program_read.rs. Keep this restricted to this fixture. A product writer would need a validated shell, a distinct acquisition entry point, typed observation export, durable parent and refusal records, and cancellation propagated across the entire acquisition. Guardian should independently test equal-valued rewiring, replay, limits, interface metadata and the possibility that identity disappears at projection. No retirement is claimed.

## Two source states

The distribution's bench/native-learner is the original v0.1 used for the four qualifications. The research worktree has the v0.1.1 content-sharing correction. Confirm the original study with the original source. The patch changes only the example. The final corrected file is also in receipts/main-after-sharing.rs. To repeat the later sharing check in a disposable checkout with the original example built and the environment above still active, run the following from its root.

```sh
cp "$CARGO_TARGET_DIR/release/native-fit" "$out/native-fit-start"
git apply bench/native-audit/sharing.patch
LINK_ONLY=1 bash bench/native-learner/build.sh
python3 -B bench/native-audit/sharing.py "$out/native-fit-start" "$out/sharing"
```

For a study begun with the corrected source, audit the resulting run against that same corrected source. A fresh binary may give different checkpoint IDs through binary provenance. For every archival integrity check keep the distribution unchanged. The archived binaries are the measured arm64 macOS executables. Source rebuilds are preferred.
