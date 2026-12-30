# Reproducing the universal graph experiments

The report, sources, compiled study runners, pre-fit manifests, input specifications, model tickets, evidence, scores, replays and raw pilots live together. Run the commands from the directory containing this file. All paths below are relative to it. The local machine used Darwin arm64, rustc 1.98.0 (88d9e12ae), Cargo 1.98.0 and Python 3.12.2. No external Python packages are required for the studies. Python orchestrates Rust, compares records and aggregates results. All simulated world generation, vocabulary choice, fit, prediction and intervention are Rust. Rebuild compiled binaries for other platforms. Even on the same platform a rebuild may have different binary bytes or timings.

## What to open first

* REPORT.md gives the findings and their limitations. Tables in tables/ use one row per metric and condition, with fitted populations as replicates. There are also paired comparisons, counts, costs and test-specific audit tables.
* DESIGN.md records hypotheses and amendments in order. CONFIRM.md, ASK.md, COMMAND.md, STREAM.md, JOINT.md, FLAT.md and QUEST.md cover the seven frozen campaigns. COMPOSITION.md, COVERAGE.md, CONTEXT.md, EQUALITY.md, FRONTIER.md, FOLD.md, REVISIT.md and EXTENDED.md cover supplemental evaluation. STATUS.md is a working log, including earlier queue states and plans that have since completed.
* Each runs/STUDY folder is a snapshot. freeze.json covers input specs, runner, source and executable. models.json covers training outputs before scoring. Files with suffix .model, .eval, .replay, .spec and .fit are JSON lines. .receipt holds hashes, wait4 user time, elapsed time, exit status and peak RSS in bytes. A model ticket also carries replication settings for generating held-out worlds. These settings do not all enter inference. Never use ticket file length as the learned program size.
* runs/early, the other pilot folders and development snapshots document the path, including failed runs. They are not confirmation observations. Use the corresponding source snapshot for a historical pilot. The final root source is the last common runner, with extra score-only programs in the corresponding supplemental directories.
* runs/x73 holds changed-dependency replications and runs/reverse stores independent refits with seed order reversed. REPLICATION.md describes the checks. runs/check-core.log is a successful readback of original and cross-edition evidence. The executable bit, binary signing and local execution policy can differ on another computer.

## Verify the preserved evidence first

Use a fresh copy for work that writes files. Original snapshots use exclusive writes. Existing receipts are checked for resumability. No network or credential is required for verification.

```sh
perl -e 'alarm 1200;exec @ARGV' python3 verify_evidence.py original edition fit
perl -e 'alarm 120;exec @ARGV' python3 audit_unroll.py
perl -e 'alarm 180;exec @ARGV' python3 pack_audit.py
```

The verifier checks file hashes, specification counts, model identity where recorded, paired non-clock equality and restoration counts. The reverse refit check reports the number of groups actually completed. On another host a Python installation with hashlib.file_digest and strict zip support is needed. Verification uses assertions, so leave Python optimisation disabled.

## Original release and source identity

QLM base 3ea9c143b8ca79ca5220659753e9ef002ff69770, worktree branch research/universal-graph-20261227, path bench/ug. The new experiment is confined to that worktree. It is a standalone Cargo workspace. It intentionally does not link QLM production crates. The vendor directory is a Git export of published Knotrail 0.7.7 at 48b4537ee1825a1fa9531697b785ea0726e22099. The second copy under runs/transport/vendor is 0.7.3 at ac37f0aa8511b4bf7d5967a2915cb42c0cbd51af. Original licenses are included. Cargo.lock pins registry dependencies. An offline build requires the small registry dependencies already in the local Cargo cache. On a new machine use a normal locked fetch first if needed.

```sh
perl -e 'alarm 120;exec @ARGV' cargo fmt --check
perl -e 'alarm 1200;exec @ARGV' cargo clippy --release --offline --locked -j 1 --all-targets -- -D warnings
perl -e 'alarm 1800;exec @ARGV' cargo test --release --offline --locked -j 1
perl -e 'alarm 1800;exec @ARGV' cargo build --release --offline --locked -j 1
```

## Direct Rust example

This example executes one fitted population without Python. It checks only the first archived specification in the last main campaign. Run from the experiment root. Use a new output path, never the archived filenames.

```sh
set -eu
out=$(mktemp -d)
head -n 1 runs/quest/edit-0.spec > "$out/one.spec"
perl -e 'alarm 300;exec @ARGV' target/release/ug quest < "$out/one.spec" > "$out/one.model"
perl -e 'alarm 300;exec @ARGV' target/release/ug challenge < "$out/one.model" > "$out/one.eval"
wc -l "$out/one.eval"
```

The expected count is 224 score rows. JSON-lines mode is common to every CLI. For exact campaign history use each archived ug or build from its matching frozen source. Kernel versions changed as operations were added.

| Campaign | Train | Evaluate |
|---|---|---|
| confirm | train plus a fresh .fit file path | eval |
| ask | ask | audit |
| command | lex | read |
| stream | stream, or sentence for language | history, or readtext |
| joint | joint, or compact for packed | contest, or expand |
| flat | flat | listen |
| quest | quest | challenge |

## End-to-end reproduction

This refits the first four populations in every group of a campaign, reevaluates them and verifies all non-clock fields against the archive. Set count to zero to include every population. Use a different empty destination each time. Limits below are elapsed seconds per command, not implicit search parameters. Slow machines may need larger wall limits.

```sh
out=$(mktemp -d)
for k in confirm command ask stream joint flat quest
do
  perl -e 'alarm 4800;exec @ARGV' python3 reproduce.py "$out" "$k" 4
done
```

To rebuild one historical runner, copy the archived source, manifest and lockfile into an empty experiment folder. Give it a private copy of the vendor export. The other campaign names work identically.

```sh
out=$(mktemp -d)
cp -R runs/command/src runs/command/Cargo.toml runs/command/Cargo.lock vendor "$out/"
perl -e 'alarm 1800;exec @ARGV' cargo build --release --offline --locked -j 1 --manifest-path "$out/Cargo.toml"
perl -e 'alarm 1800;exec @ARGV' python3 reproduce.py "$out/check" command 4 "$out/target/release/ug"
```

The historical Python launchers in runs/STUDY implement setup, train, eval and replay. For a completely new campaign copy the .py and .md inputs, src, Cargo.toml, Cargo.lock and executable ug to a new root. Run its campaign.py for confirm or STUDY_campaign.py otherwise, passing that directory and the stage name. Run the stages in order and keep each freeze. The original .spec files are the authoritative population list. Use the archived launcher, as the shared root evolved during development.

## Rebuild tables and inspect the added audits

In a copy of the evidence tree the following commands regenerate derived tables. Percentages use 0–100 units. Raw counts remain in the Rust output. In the compact command scorer the action flag is deliberately disabled on mixed layouts. In the ordinary route scorer exact_trace is unavailable for repeated programs. The supplement checks them separately. In tables/questions.csv false counts a singleton wrong on the sampled new masks. In tables/coverage.csv false_single counts failure on any eligible training-string mask. Mistaking a missing prediction for a detection or vice versa changes the interpretation of the misspecified conditions.

```sh
perl -e 'alarm 1200;exec @ARGV' python3 metrics.py confirm command ask stream joint flat quest
perl -e 'alarm 1200;exec @ARGV' python3 paired.py confirm command ask stream joint flat quest
perl -e 'alarm 300;exec @ARGV' python3 fixed_work.py
perl -e 'alarm 300;exec @ARGV' python3 quest_all.py
perl -e 'alarm 300;exec @ARGV' python3 costs.py
perl -e 'alarm 300;exec @ARGV' python3 coverage_audit.py
perl -e 'alarm 300;exec @ARGV' python3 composition_summary.py
python3 show.py confirm 'right exact_trace' p=test g=dense-08-12
```

Additional Rust commands use the corresponding supplemental binary. Run runs/unroll/ug eval with runs/confirm/loop-08-12.model as stdin. Run runs/coverage/ug coverage with each runs/quest/edit-*.model separately. Run runs/composition/ug combine with each runs/flat/vary-*.model separately, preserving the 64 populations in original order. coverage.sh and the sealed runs/composition/composition_run.py handle their paired replays. No new fitting occurs in these additions.

The archive excludes build caches and Python bytecode. No command here needs production data, checkpoints, uncommitted builds, API services or a remote repository.

## Additional diagnostics and report editions

The two later score-only audits are [context coverage](CONTEXT.md) and [finite actor equality](EQUALITY.md). Neither contributes learning or selects a different archived model. Each has a source snapshot under runs, with a local manifest referring to ../../vendor. Use the following to verify receipts and reconstruct the extra tables in a working copy.

```sh
perl -e 'alarm 300;exec @ARGV' python3 context_audit.py
perl -e 'alarm 300;exec @ARGV' python3 equality_audit.py
```

For a fresh score from the frozen executables, use contexts with each runs/quest/edit-*.model, equality quest with each runs/quest/edit-*.model, and equality flat with each runs/flat/vary-*.model. Send one file at a time on stdin. The scripts runs/context/context_run.py and runs/equality/equality_run.py invoke the respective binaries. They resumably check already completed outputs. The first expects the directory runs/context as its first argument and the second expects runs/equality. Their second argument is seal once for a new snapshot, then eval and replay. See each freeze.json for the exact sources and dependencies.

The supplied REPORT.html is an offline reading edition of REPORT.md. The Markdown report is assembled from the ordered report directory. Rendering the optional reading edition uses Python Markdown 3.6. No extra package is needed to run the experiments or verify evidence. Rebuild the two report editions in a working copy using the following.

```sh
perl -e 'alarm 120;exec @ARGV' python3 render_report.py
```

## Sharing and retention stress tests

[FRONTIER.md](FRONTIER.md) explains the deliberately preserved mixed-length failure under runs/frontier. Use **runs/frontier-fixed** to reproduce the corrected comparison. [FOLD.md](FOLD.md) and [REVISIT.md](REVISIT.md) describe the additional executions. No program synthesis is performed by those supplemental commands. The full joint refit with the new length precondition is saved under runs/checked.

Run the following in a copy to verify the diagnostics, reconstruct tables and read back the original joint comparison.

```sh
perl -e 'alarm 300;exec @ARGV' python3 frontier_audit.py
perl -e 'alarm 300;exec @ARGV' python3 fold_audit.py
perl -e 'alarm 300;exec @ARGV' python3 revisit_audit.py
perl -e 'alarm 300;exec @ARGV' python3 clock_check.py
out=$(mktemp -d)
perl -e 'alarm 3000;exec @ARGV' python3 reproduce.py "$out/checked" joint 0 runs/frontier-fixed/ug
```

Each source snapshot has its own Cargo.toml, Cargo.lock, src, binary ug and input first-four.model. The first four original packed-12-192-2 model lines are required. Each script uses its own sealed files and the shared external vendor directory. The commands below operate on new files and execute the graph directly without Python. Change forward to reverse for the second measurement order. The two passes can order their records differently.

```sh
out=$(mktemp -d)
for pair in frontier-fixed/frontier fold/fold revisit/revisit
do
  dir=runs/${pair%/*}
  action=${pair#*/}
  perl -e 'alarm 1800;exec @ARGV' cargo build --manifest-path "$dir/Cargo.toml" --locked --offline --release -j 1
  perl -e 'alarm 1800;exec @ARGV' "$dir/target/release/ug" "$action" forward < "$dir/first-four.model" > "$out/$action.eval"
done
```

The full-source rebuild check uses clean_build.py. It copies each historical source into an empty temporary folder with an isolated Cargo target and registry cache access, compiles offline and saves the binary, build log and file hashes in a new destination. It repeats the four-specification subset on the original 0.7.7 dependency and repeats all three late stress experiments using the QLM-pinned 0.7.3 dependency. Use Python 3.12 or later.

```sh
perl -e 'alarm 1200;exec @ARGV' python3 clean_build.py runs/clean check
out=$(mktemp -d)
perl -e 'alarm 7200;exec @ARGV' python3 clean_build.py "$out/check" build
```

## Final replication and readback

[EXTENDED.md](EXTENDED.md) records the remaining-seed comparison. A copy of the existing ticket differs only in its enumeration allowance. The original was never overwritten. The extra program tests under runs/layer-property share the layer implementation and add a test-only source module. The commands below read back the stored results and rerun the finite contract tests. Run from the archive root in a working copy.

```sh
perl -e 'alarm 120;exec @ARGV' python3 extended.py check
perl -e 'alarm 1200;exec @ARGV' cargo test --manifest-path runs/layer-property/Cargo.toml --release --locked --offline -j 1 -- --nocapture
perl -e 'alarm 120;exec @ARGV' python3 claims.py
perl -e 'alarm 1800;exec @ARGV' python3 check_tables.py
```

The last command rewrites the 26 derived CSVs and checks byte equality against the files in place before it started. Run it in a copy. [Complete readback](runs/complete-readback.log) and [clean release demonstration](runs/release-readback.log) record the local checks. To rerun the additional 12 dictionaries from scratch, make a new copy of extended.py with its root variable pointing at a fresh empty folder. Place EXTENDED.md and a copy of that revised script in the folder. From the experiment root run that script with seal, then execute, then check. The script uses the frozen fold and revisit binaries and their rebuilt older-runtime equivalents in runs/clean.
