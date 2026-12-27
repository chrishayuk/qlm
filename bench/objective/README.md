# QLM research • Objective selection 0.3

Standalone Rust benchmark on the native engine. No engine or production training changes. See DESIGN.md and PLAN.md for contracts, budgets and supplied knowledge. REVIEW.md gives the outstanding Guardian review. Use a fresh directory for each run. The paired result archive contains REPORT.html, frozen inputs and full sources.

## Reproduce

Run from the root with the pinned Cargo dependencies cached, Rust 1.98, Python 3.12 and Bash. Use cargo fetch --locked if the local dependency cache is empty. Python invokes Rust, prepares text, checks outputs and reports. It never supplies a learned decision. For identical historical checkpoint stamps use a clean engine checkout at cbb764f45fb7bc209bee98c7359c495efc4abd17 with the three research directories under bench overlaid from research-source.tar.gz. A plain source export without Git can have a different engine revision. The comparison deliberately fails on changed content identifiers.

```sh
a=/absolute/path/to/qlm-native-objective-20261227
dest=$(mktemp -d)
git worktree add --detach "$dest/base" cbb764f45fb7bc209bee98c7359c495efc4abd17
cd "$dest/base"
tar xzf "$a/research-source.tar.gz" bench/native-learner bench/native-selection bench/objective
export CARGO_TARGET_DIR="$dest/cargo"
perl -e 'alarm 5400;exec @ARGV' bash bench/objective/reproduce.sh "$a" "$dest/new"
```

The two 1,000-program studies run without archived inputs. The text and matched controls require inputs/books, inputs/vocab, inputs/corpus and inputs/v01. Prior checkpoints are frozen experimental inputs. Old executables in the archive are provenance only. Only run locally built software. The prefix trials are word-only. Tests assume trusted data from the generator. Do not serve these benchmark commands.

## Native example without Python

Use a new root and the repo working directory. The separate commands expose the training, objective, query and assessment boundaries.

```sh
set -eu
d=$(mktemp -d)
export CARGO_TARGET_DIR="$d/target" NATIVE_OUT="$d/obj" CARGO_BUILD_JOBS=1 CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_DEBUG=0
perl -e 'alarm 4800;exec @ARGV' bash bench/objective/build.sh
"$d/obj" bank "$d/source" 73031 1000 5000 200000
"$d/obj" goals "$d/source" 100450 100 3000
mkdir "$d/search" "$d/verify"
cp "$d/source/library.json" "$d/source/feedback.json" "$d/search/"
"$d/obj" select "$d/search" 167034 33000 1002000
cp "$d/search/selection.json" "$d/search/grown.json" "$d/search/library.json" "$d/source/truth.json" "$d/source/worlds.json" "$d/verify/"
"$d/obj" assess "$d/verify" 100000000
```

Every numeric winner is a zero-based index into native Library entries in sorted content ID order, or a content ID in grown.json. Questions use x = index − 16. held.json stores [correct, defined targets, operation refusals]. Null denotes no returned model. Outputs on missing models count as failures. Program graphs remain executable through qlm_program. The row index and question cache are disposable. No scorer or program from this research has been promoted.

Strict same-binary replay uses `python3 bench/objective/compare.py ORIGINAL REPLAY`. A fresh fitter binary can change the producer stamp, checkpoint IDs and derived model IDs. For this reason reproduce.sh calls the separate rebuilt.py comparator for matched fits. It reports strict differences and checks the actual binary hashes, canonical IDs, mapped derivations and remaining content. A build with a different QLM source revision will still fail. Raw files remain unchanged.
