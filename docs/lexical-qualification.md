# Lexical candidate qualification

**Experimental only.** The graph replay checks pass locally on Apple silicon. The current rule admits spans on every independent-letter corpus tested. Retention alone cannot establish that the learner discovered a useful dependency.

## How selective is the rule?

The [Rust diagnostic](../crates/qlm-api/examples/lexical_qualification.rs) fits 100 stories of 128 ASCII bytes for each seed from 1 through 64. The two null generators draw letters a–h independently with uniform or inverse-rank frequencies. The positive control follows an eight-letter cycle with random starting points. Stories have fixed lengths and an explicit stop, so boundary effects and frequency estimation can still matter.

The first 80 stories supply candidates. The next 20 supply checks. A key counts once per fit even if it occurs many times. The table aggregates the [192 fit records](../scripts/qualify/lexical/controls.jsonl). Recorded and retained counts are split by key length in each record.

| Corpus | Fits retaining any span | Retained / recorded keys | Fits retaining `a` | Helped / hurt on further draws |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 64/64 | 3,743 / 98,068 | 12 | 6 / 6 |
| Inverse rank | 64/64 | 4,379 / 116,898 | 42 | 30 / 12 |
| Cycle | 64/64 | 1,024 / 8,192 | 64 | 64 / 0 |

For an exploratory follow-up we fixed the key `a`. Wherever retained, we withdrew only that key, scored 20 further stories from seed + 10,000 with and without it, then restored it. “Helped” counts fits where enabling it reduced total bits across the 20 stories. The enabled key saved 1.19 bits across 30,720 uniform bytes, 13.23 across 107,520 inverse-rank bytes and 177.28 across 163,840 cycle bytes, including stop costs. Cycle strings can recur exactly. These conditional totals measure a single intervention and cannot estimate the contribution of all spans.

Many candidates compete on a small check set. The four-occurrence minimum, two-check minimum, one-bit threshold, 16-byte span limit, 128-byte lookup bound, equal blend and 1e-8 floor are supplied choices. Neither the repeating [teaching fixture](../examples/data/vocabulary.txt) nor these controls justify their values. A replacement rule needs independent calibration, a matched simpler predictor and a new confirmation population.

## What was verified?

| Measurement | Scope |
| --- | --- |
| Default `qlm-foundation/2` | Seven equal JSON result objects against `b6749470` in the [cold lifecycle](../scripts/smoke.sh). [Digests](../scripts/qualify/lexical/lifecycle.json) cover fit, prediction, generation, evaluation, append, child and parent reopen. Python, RPC and HTTP conformance covers this learner only. |
| Lexical surface | Opt-in Rust API, CLI and native Workbench lab. The [CLI demo](tokenization.md) checks the 257 outcomes at one prefix, the selected key itself. |
| Wider restoration | [controlled_lifecycle](../crates/qlm-api/src/tokenization.rs) compares every output bit after restoring `un` at 487 prefix visits across ten fixture lines and three probes, including repeated empty prefixes and partial UTF-8. Withdrawal must change at least one row and each changed prefix must end in `un`. |
| Current graph | [Tests](../crates/qlm-lexical/src/tests.rs) count declarations and uses against traversal from authority, check exact page boundaries and growth, compare a paged append to fresh fit, shrink the ledger and reject an injected orphan. Parent revisions remain accessible. Historical storage remains allocated. |

### Reproduce with the checkout

Run from the workspace root. The independent letter controls require no corpus download. The full run creates 192 small local repositories. For the default comparison set `BASE` to the release CLI built from a separate checkout of `b6749470`.

```bash
d=$(mktemp -d)
s=scripts/qualify/lexical
cargo test --locked --release -p qlm-lexical
cargo test --locked --release -p qlm-api --features foundation2 controlled_lifecycle
cargo build --locked --release -p qlm-api --features foundation2 --example lexical_qualification
x=target/release/examples/lexical_qualification
"$x" controls "$d/runs" 64 > "$d/results.jsonl"
python3 -B "$s/verify.py" "$d/results.jsonl"
python3 -B "$s/verify.py"
cargo build --locked --release -p qlm-cli --features foundation2
python3 -B "$s/verify.py" "$BASE" target/release/qlm > "$d/default.json"
cmp "$s/lifecycle.json" "$d/default.json"
```

## External inputs and limits

The following observations used previously exposed inputs. Only aggregates, fingerprints and the procedure are included. The original stories, prompts and predicted rows remain private.

* **Complete text.** A fit on the first 1,000 training stories scored 100 other rehearsal stories at **1.438766 bits per byte**. The [record](../scripts/qualify/lexical/natural.json) includes 71,982 bytes and 100 stops costing 389.55 of 103,565.28 bits. Story identities were distinct after folding case and whitespace. All 100 occur in the larger training stream. This is a held-out measurement for the 1,000-story fit only. There is no estimated gain over an alternative here.
* **Scale and cold replay.** A separate direct fit on all 100,000 stories produced a new revision pin. A separate process reopened it. On 1,044 exposed prompts, the ordered proposals and all 257 probabilities per prompt agreed with the archived reference at `c865be85` after excluding the changed proposal pin. [Fingerprints](../scripts/qualify/lexical/replay.json) identify the inputs and result. One local direct build took 36.95 s and peaked at 5.61 GB. One reopen plus replay took 37.80 s and peaked at 4.83 GB. This tests reconstruction and cost. It measures neither predictive accuracy nor the quality of generated stories.

To repeat these measurements with access to the matching inputs, use the same shell and set `TRAIN` to the ordered NUL-separated stream without a trailing separator, `HELD` to the JSON array of 100 stories and `INPUTS` to the JSON array of 1,044 prompts. Verify their SHA-256 values before comparing results.

```bash
shasum -a 256 "$TRAIN" "$HELD" "$INPUTS"
"$x" natural "$d/small.db" "$TRAIN" "$HELD" > "$d/natural.json"
cmp "$s/natural.json" "$d/natural.json"
pin=$("$x" scale "$d/big.db" "$TRAIN")
echo "$pin"
for i in 1 2; do
  "$x" replay "$d/big.db" "$pin" "$INPUTS" > "$d/$i.jsonl"
done
cmp "$d/1.jsonl" "$d/2.jsonl"
shasum -a 256 "$d/1.jsonl"
```

## One representation and portable replay

Every new lexical fit uses pages-v3, even for one empty story. The definition records the exact pure Rust `libm` version used for qualification, witness checks and scoring. Earlier experimental definitions require the frozen worker at `c865be85`. Keep the original graph and pack together. No historical loader is present.

The 1,000-story fit, open and 100-story scoring run took 1.91 s and 213 MB peak with the original small layout, 1.21 s and 209 MB with pages alone, then 0.94 s and 206 MB with pinned logarithms. These are single local observations with warm caches possible. Total bits and stop costs agreed exactly. The evidence digest changed with arithmetic. Probability and proposal fixtures retain their original expected values.

The [exchange example](../crates/qlm-api/examples/lexical_exchange.rs) fits a public lesson including NUL, Unicode and mixed line breaks. A macOS ARM64 host and an emulated ARM64 Linux guest using musl each fitted it and opened the other's actual database. Both produced this [pin and digest](../scripts/qualify/lexical/exchange.txt). Reopen checks the whole ledger. The digest includes spelling identities, 257-way rows at every byte boundary of the selected strings, scores and an audited gain. No tolerance is used. This small fixture stored its state in the database. The [workflow](../.github/workflows/lexical-exchange.yml) exchanges the complete directory across macOS, Linux and Windows. Hosted results are pending.

Run on each host, copy the other host's entire `fixture` directory to `peer`, then run the last three commands.

```bash
cargo build --locked --release -p qlm-api --features foundation2 --example lexical_exchange
worker=target/release/examples/lexical_exchange
mkdir fixture
"$worker" fixture/model.db > fixture/receipt
read -r pin digest < peer/receipt
"$worker" peer/model.db "$pin" > replay
cmp peer/receipt replay && cmp fixture/receipt replay
```
