# QLM v0.4 • ambiguity and acquisition

Isolated benchmark. See DESIGN.md, PLAN.md and REVIEW.md. The result bundle includes REPORT.html, source archives, pinned revisions, inputs, per-outcome records and verification. All model choices and execution are in Rust. Python prepares text, runs separate processes and reports outcomes. The archive's headers are anonymous QLM checkpoints with fixed alphabet sizes. They create bounded native sessions. Their empirical logits do not score the main language experiment.

## Full replay

Use Rust 1.98, Bash, Python 3.12 and locally cached dependencies. Start at the checkout root or expand research-source.tar.gz into a new directory. Use absolute paths. The pinned Knotrail source must be a checkout of da17de7f90a6431fc90a43d95a83e1405257ef31. The additional feature is enabled only in the isolated Knotrail build. If needed, populate the Cargo cache with cargo fetch --locked for both checkouts. The archived inputs are read only.

```sh
a=/absolute/path/to/qlm-native-ambiguity-20261227
r=$(mktemp -d)
export CARGO_TARGET_DIR="$r/cargo" KTARGET="$r/knotrail"
export K=/absolute/path/to/pinned/knotrail
perl -e 'alarm 5400;exec @ARGV' bash bench/uncertainty/reproduce.sh "$a" "$r/run"
```

The script uses a fresh destination and does not require archived executables. The earlier empirical bases in inputs/books are native frozen checkpoints from v0.2. The stock models can be reconstructed using bench/native-selection/prose.py. Optional fresh shell creation uses QLM=/absolute/path/to/qlm bash bench/uncertainty/headers.sh NEW_DIRECTORY. The disposition of the weights in fitted.json is a research receipt for this benchmark. They are not installed in a new checkpoint section. A different platform, compiler, engine or floating-point library may cause strict comparisons to fail.

## Rust only

Run at checkout root with a new workspace target and extracted result directory in a. The short form keeps synthetic fixtures together. The full panel copies only the training fixtures to learn, verifies the seal and scores separately. Use trusted benchmark inputs only.

```sh
set -eu
r=$(mktemp -d)
export CARGO_TARGET_DIR="$r/cargo" NATIVE_OUT="$r/amb" CARGO_BUILD_JOBS=1 CARGO_PROFILE_RELEASE_OPT_LEVEL=1
perl -e 'alarm 3600;exec @ARGV' bash bench/uncertainty/build.sh
mkdir "$r/seed"
"$r/amb" generate "$a/headers/16/model" "$r/seed" 701977
"$r/amb" fit "$a/headers/16/model" "$r/seed" 32
"$r/amb" test "$a/headers/16/model" "$r/seed" 32
mkdir "$r/text"
"$r/amb" text "$a/headers/128/model" "$r/text" "$a/main/frankenstein-word/source/documents" word
"$r/amb" fit "$a/headers/128/model" "$r/text" 32
"$r/amb" test "$a/headers/128/model" "$r/text" 32
```

## Inspect

* main/CASE/source contains observations and, for synthetic cases, hidden teacher metadata. learn/responses.json gives training likelihoods by observation and graph. learn/fitted.json records weights, policies and losses. Output columns are uniform then 64 native addresses for synthetic, or orders 1, 2, 4 then the addresses for text.
* test/scores.json gives [label, method map] per position. Method values are [target probability, top class, top named symbol, END probability, Brier]. The last two symbols are other and END on text. All 18 synthetic symbols are outcomes. In that arm use top class. The trace covers the first document. cold records observations from sessions with links absent. cross reuses another book's weights with local tables.
* summary.csv gives total positions and hits. Lexical hits use the highest named alternative with unknown targets counted as misses in word accuracy. Use n minus ends as denominator. Brier is measured only for the fixed panel. Rolling placeholder zeros are unavailable. Character and word bits have different units.
* recent and wide store [label, method map] with [target probability, top named alternative]. Growth happens on earlier blocks only. The other panel files carry their protocol names. allocation.txt fields are successes, errors, abstentions, labels, synthesis steps, known successes, active false accepts, fresh searches, composition searches and net utility per problem.
* The probe receives likelihood columns produced by native QLM fits. Each tuple compares one intervention against a newly constructed session on the same graph. Probe records store f64 loss bits in integer form. See speculate.rs. No speed comparison with an optimal flat cache is implied.
