# Delivery regression replay

Use a clean checkout of the exact review head with a private target directory, the locked Rust toolchain dependencies and Python 3.11+ for reporting. Record the head and binary digest. Rebuild on every revision. The commands below assume the macOS release host and Q set to the absolute path of the existing qualify archive. Its sibling research repositories and immutable requests must remain mounted at the original paths. Do not copy raw prompts or model data into Git. Missing inputs block verification.

## Baseline and combined revision

```sh
set -eu
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
head=$(git rev-parse HEAD)
test -z "$(git status --porcelain)"
perl -e 'alarm 120; exec @ARGV' cargo fmt --all --check
perl -e 'alarm 1800; exec @ARGV' cargo clippy --workspace --locked --all-targets -- -D warnings
perl -e 'alarm 5400; exec @ARGV' cargo test --workspace --locked -- --test-threads=4
perl -e 'alarm 1800; exec @ARGV' cargo clippy --workspace --release --locked --all-targets -- -D warnings
perl -e 'alarm 1800; exec @ARGV' cargo build --workspace --release --locked --lib --bins
perl -e 'alarm 1500; exec @ARGV' bash tests/release/story.sh "$Q" target/language
perl -e 'alarm 1800; exec @ARGV' python3 -B tests/release/frozen.py "$Q" target/release/qlm "$head"
perl -e 'alarm 3600; exec @ARGV' cargo test --workspace --release --locked -- --test-threads=2
perl -e 'alarm 1800; exec @ARGV' python3 -B scripts/architecture/invariants.py
perl -e 'alarm 120; exec @ARGV' python3 -B -m unittest discover -s scripts/architecture -p test_review.py
perl -e 'alarm 120; exec @ARGV' python3 -B scripts/architecture/test_python_boundary.py
perl -e 'alarm 1800; exec @ARGV' sh scripts/architecture/graph-dependence.sh target/relationship-check
```

Run the base revision's architecture review and Python boundary checks in CI, including the Rust-only job. The story scorer compares 320 observed-prefix costs (55,336 words), including internal sentence boundaries with no extra final END. The Native 1 panel uses 200 greedy openings. COMPOSE-005 uses 600 spent factual requests with distributions and evidence plus 200 openings. For each panel compare the ordered SHA-256 digests of every raw response after substituting only engine_revision fields. Repeat in a fresh process and require identical raw bytes including the header. The original response references are 3964c6f4 and 138059bf respectively. A declared semantic change requires separate causal review and results, never silently changing a baseline.

`frozen.py` pins a digest of whole responses, and a response's evidence reports node numbers. A change that makes a node in the middle of a session (as the clause read's two word-set nodes do, at the first read that finds a clause) numbers every later node higher and so changes the digest with no prediction changed. Expect it: compare the two revisions' responses field by field, show that only node numbers moved, by one constant amount, and that no probability or predicted id did, then re-pin with that evidence after the guardian's assessment.

## Causal intervention

```sh
D="$Q/native2-20261222/delivery"
P="$Q/run-20261222/compose-005-repro-a1302561"
perl -e 'alarm 1200; exec @ARGV' cargo build --release --locked -p qlm-block --example compose_measure
perl -e 'alarm 900; exec @ARGV' target/release/examples/compose_measure arms "$P/regulated" "$D/intervention.text" "$D/intervention.key" "$D/intervention.labels" >target/panel.arms 2>target/panel.causal
cmp target/panel.arms "$D/review322/combined/main.arms"
cmp target/panel.causal "$D/review322/combined/main.causal"
```

Check the original inputs against arms.sha256 in the review322/combined archive. The reference has 512 changed removal distributions, 512 exact irrelevant controls, 512 restorations and 512 replays. The corresponding first choices fall from 156 immediate and 22 delayed to zero on both panels. This diagnostic uses supplied edits and no qualification data.

## Frozen refits

With only Q supplied, the following audit checks the nine request, baseline manifest and output triples in refits.json, plus their parent vocabularies and arrays. It performs no fits. On mains power only, use the second command to reproduce the same registered fits sequentially for a release head. Allow space for nine separate checkpoint directories. Each request uses its original immutable parent. Preserve exact input files and timestamps. Archive the outputs, progress and binary digest. The script checks the recorded revision and binary, array bytes, vocabulary, fit result, corpus and manifest. It excludes the derived checkpoint ID and the current writer's engine metadata from cross-build equality.

```sh
perl -e 'alarm 180; exec @ARGV' python3 -B tests/release/refits.py "$Q"
perl -e 'alarm 49000; exec @ARGV' python3 -B tests/release/refits.py "$Q" target/release/qlm "$head" target/refits reuse clause mixed additive regulated linear table 2-full 7-control_b
```

For B2Y, run the archived package's SHA256SUMS verification, qlm-chat info and the documented greedy opening in that package only (source: tag `archive/model/del3-b2y`). Require checkpoint 08a5777f and engine fcfcf2c. Workbench must use its normal load and request path against the actual release binary. Report the installed engine and candidate separately.

## Copy with spelling

Set DEL4_S2B to the existing delivery-2026-12-12/del3/b2y-mv16-s2b migration fixture. Supply absolute paths to separately built CLI binaries. The runner checks the checkpoint ID and every array and requires ordinary copy evidence and exact output across independent processes. Each binary must also match the archived digest. Keep historical B2Y separate.

```sh
perl -e 'alarm 800; exec @ARGV' python3 -B tests/release/open_vocab.py "$DEL4_S2B" \
  "$MAIN_CLI" 42a37bc8433e3009d3fd6e8c053c3624831fa14e \
  "$REVIEW_CLI" 29cf333c7b52a6f74e100337e9d6732b2be92724 \
  "$ORIGINAL_CLI" e35cecbd3986ef78ada9bf59745ed27e36bb9d60
```

## Custody and deferred reference checks

Verify [Gym custody](custody/RELEASE-CUSTODY.md) against the open archive. Run the verifier from the root containing qualify with sibling qlm-maths. The original exposure tables stay with Gym. Keep the 5,974 exposed prompts and their families outside acquisition, tuning and qualification.

Run `perl -e 'alarm 30; exec @ARGV' python3 -B -m unittest discover -s tests/release/resume` for synthetic checker tests. Run `python3 -B tests/release/resume/audit.py pair.json` under a 30-second bound on one measured pair only after [independent gates](../../docs/release/combined.md). The expected occurrence order comes from the frozen mapping. The first fork changes only the cue. The second repoints a live, resolvable identity to the rival. Collect ordinary Rust session events and process, history, budget and row digests. Missing instrumentation is unobserved. Never manufacture empty event lists. The checker cannot prove trace provenance, learned selection or full panel coverage.

See the [consolidation register](../../docs/release/consolidation.md) for remaining gates.

## Independent lifecycle and Workbench checks

Use the following commands in Bash with the exact source objects present. The archive tests build in new directories. The combined tree below is historical diagnostic evidence only. Regenerate the dependency order and recalculate merge bases when heads change. No branch or release reference moves.

```sh
set -eu
perl -e 'alarm 1200; exec @ARGV' bash tests/release/lifecycle.sh 12f372ef0cbddec394643d252998c39e1cd2cc04 target/d4-replay
# Use only a reviewed correction containing ordinary reference transport.
tree=$(git rev-parse '12f372ef0cbddec394643d252998c39e1cd2cc04^{tree}')
test "$tree" = 7e0ee331d1d56ac8601dfba2bfaeb981baee6d63
scratch=$(mktemp -d)
CARGO_BUILD_JOBS=1 CARGO_PROFILE_TEST_DEBUG=0 perl -e 'alarm 1800; exec @ARGV' python3 -B tests/release/committed.py "$scratch/source" "$tree"
wb="$Q/workbench-consolidation-42a37bc8"
perl -e 'alarm 1100; exec @ARGV' bash tests/release/workbench.sh "$PWD/target/release/qlm" "$(git rev-parse HEAD)" "$wb/engines/shipped" ae6a160a2acee1ef22ac6867410f877271c517ac target/wb-evidence
```

The unmodified tree must pass logged transport, numeric commitment, slot commitment and quantity edit checks. The transport case supplies a statistical token and a matched observation. The child processes must reconstruct the earlier Result from transitions alone. This does not establish autonomous production, learned selection or a suspended consumer.

The [reviewed Engine revision](https://github.com/chrishayuk/qlm/commit/12f372ef0cbddec394643d252998c39e1cd2cc04) must be present locally. The lifecycle prefix has equal next rows even when the fully bound arm has two effects and the partial arm has none. Check those facts independently, including equality with the no-edit arm. The additional matched endpoint test uses the same two edits in both arms, varies only the target endpoint, checks ordered pins and requires the preference between the two endpoint words to reverse. Both edit orders must give identical row bits and exact replay. This measures relative preference only. The separate immediate and resumed binding test checks role pins. Both direction controls now run directly from the Engine tests through `committed.py`. The duplicate Delivery fixtures were removed.

The arithmetic and protected-edit probes use unlogged supplied writes through the graph API. They cannot be reconstructed from session history. Keep them outside the ordinary replay claim. In the Engine test `changing_a_pin_changes_the_acquired_double_and_excludes_the_old_use` a supplied owner switches between two quantities and back. The fixture obtains each payload from the pinned endpoint. The acquired double invocation must produce 6, 10 and 6 in order, with old products ineligible even after returning to the first endpoint. This checks a changed reference, independent of payload mutation at a fixed endpoint.

The `repoint.rs` check supplies earlier Results and commitments. It requires the ordinary dependency writer to pin each use. All three protected revisions must refuse atomically. All six independent controls must stay editable and suppress stale operands.

For the historical [raw overwrite failure](../../docs/release/preflight.md), use the verifier and instructions at [4572dc83](https://github.com/chrishayuk/qlm/tree/4572dc83/tests/release) on 1db62eb1. The old cc12c54d tree must fail the protected assertion. Neither raw writes nor unlogged fixture binding qualify a release.
