# QLM native selection v0.2 • research only

This directory drives the unmerged example in ../native-learner. The executable belongs to a benchmark. Production QLM and Knotrail are unchanged. See DESIGN.md for supplied knowledge and PLAN.md for populations and budgets. The reusable inputs in the accompanying offline archive are bank/ (format 3 checkpoints from v0.1 seed 470030) and corpus/ (the original three prose files). Never point an output at an existing checkpoint. Execute from the QLM checkout root, using a fresh absolute directory and the locked Rust dependencies.

## Reproduce the complete qualification

Use Rust 1.98 or the version in the receipt, Bash and Python 3.12. The script wraps the Rust binaries, generates datasets, logs resource use and verifies predictions. It needs a populated offline Cargo cache. Run cargo fetch --locked first if needed. A clean Cargo target is required. No server or special engine features.

```sh
export CARGO_TARGET_DIR="$PWD/target/native-selection"
data=/absolute/path/to/extracted-results
dest=$(mktemp -d)
perl -e 'alarm 5400; exec @ARGV' bash bench/native-selection/reproduce.sh "$data/bank" "$data/corpus" "$dest/run"
python3 bench/native-selection/compare.py "$data" "$dest/run"
```

Strict comparison expects the same engine stamp, target and binary provenance. For exact historical IDs use the supplied cbb764f4 source checkout and overlay the caller. LINK_ONLY=1 reuses an existing pinned release build, including the cli. Compare only like builds. An unequal manifest is a mismatch and requires investigation. compare.py compares the complete train, evaluation, prose, vocabulary and challenge subtrees excluding cost, seals and timing fields, decompressing gzip inputs. The standard verification receipts distinguish source extraction from dependency reconstruction.

## Native example without Python

```sh
set -eu
export CARGO_TARGET_DIR="$PWD/target/native-selection"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_DEBUG=0
data=/absolute/path/to/extracted-results
bank=$data/bank
dest=$(mktemp -d)
perl -e 'alarm 1800; exec @ARGV' bash bench/native-learner/build.sh
bin=$CARGO_TARGET_DIR/release
perl -e 'alarm 120; exec @ARGV' "$bin/native-fit" "$bank/shell" "$bank/probe" "$data/train/521001/second.json" "$dest/learned" 32 4 4 100000 2000000 "--schedule=look-align,521001,$bank/prior" "$bank/other" "$bank/prior"
printf '%s\n' '{"prompt":"ice sand copper ice","max_tokens":0,"distribution":true}' | "$bin/qlm" run "$dest/learned"
LINK_ONLY=1 HARNESS=--test NATIVE_OUT="$dest/tests" bash bench/native-learner/build.sh
"$dest/tests"
LINK_ONLY=1 DRIVER=clippy-driver NATIVE_OUT="$dest/lint" bash bench/native-learner/build.sh
```

The stock run must select copper and the program must read address 2. A null checkpoint is a failed fit. Monitor exit status as well. Arguments after the output are token bound, action bound excluding HALT, new-node bound for synthesis, expansions, machine steps, optional experimental flag and source checkpoints. The first three bounds apply to all regular fits. Tournaments have a fixed optional-prefix grammar instead of a free-node search. Check the native projection and output limits. The outer alarm and subprocess limits supply cancellation. Long searches have no new cooperative cancellation API.

* --schedule=MODE,SEED,HISTORY takes a positive nonzero seed and a prior native checkpoint or a dash. Use order, align, random, random-align, direct, look, look-align, accept or accept-all. The last two test exact precomposition only. Others call the original synth refiner. A dash leaves native action order unchanged unless randomisation is requested. The fixture supplies which checkpoint served as history. No labels tell the scheduler which import to choose.
* --schedule=MODE,SEED,SIZE,GENERATION_CAP,SCREEN_JSON,HISTORY takes tournament, dense or sparse. The latter two add the post-primary diagnostics. Use up to 1,000 candidates, 64 supervised examples and eight screening observations. Inputs have no commas in paths. Each method gets its own identical limits. The screen and retrospective diagnostics each have separate allowances. Generation uses a finite permutation of action pairs. Every fitted ID is exported under the output directory. Trial hit fields hold entry, prefix index (action count means unmodified), capability ID and operation. Trace columns hold entry, prefix, exact hits and cumulative machine steps.
* --lexical declares the highest probability lexical word of the empirical shell. Both bootstrap and target must use this flag. Imported anonymous programs and rehearsal are excluded here. Bare mode is the corrected v0.1.1 example. The v0.1 sharing patch is historical and already applied.

Check summary.csv for all methods. The native rows use their own 100k cap even though the common fit-count column also covers 128-proposal tournaments. Hits are conditional on a model existing. Compare the exact96 column over all runs for end-to-end success. The latter is stricter than mean word accuracy. Time fields are diagnostic microseconds. The bank is not a trained language model.

### Three acquisition binaries

The live study evolved in stages. The archive retains fit (primary), fit2 (challenge), fit3 (lexical), the pinned qlm CLI and the corresponding source snapshots. Rebuilding the combined caller changes the binary hash and thus checkpoint and derived model ids. The combined caller also emits a null extra diagnostic key for the original tournament. Preserve the strict comparison. For a fresh combined build call the additional provenance check.

```sh
python3 bench/native-selection/rebuild.py "$data" "$dest/run"
```

It verifies canonical manifest digests and executable stamps against the actual files, maps jointly paired checkpoint ids, recomputes derived model ids from the changed parent, and allows the added null field on primary tournaments only. Learned graphs, evidence, read indices, all distributions, search traces, costs in steps and native arrays must otherwise match. The exact replay script in verification/exact.sh uses the original measurement binaries on the original platform. It requires four absolute arguments for bank, corpus, new directory and archive root. CARGO_TARGET_DIR/release/qlm must be the supplied CLI. Run compare.py on its output without provenance substitutions. Do not overwrite historical evidence.
