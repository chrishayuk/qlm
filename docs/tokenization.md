# What if a language model could discover its own vocabulary?

> The little girl found a flibberwock in the garden.

A reader can point to *flibberwock*, copy it, or guess what comes after it. Each task needs different evidence. QLM keeps the original spelling and its location so that a later computation can ask a different question about the same text.

## Four ways to read the sentence

| View | What happens to flibberwock? | What sets the boundary? |
| --- | --- | --- |
| Default Foundation | The learner can match the input spelling. A form outside the pinned output list shares an unknown outcome with other unfamiliar forms. | The [word protocol](learning.md) and the initial output vocabulary |
| Experimental subwords | A sequence of pieces can spell the unfamiliar word. Different segmentations take different amounts of context. | The selected tokenizer and its learned piece inventory |
| UTF-8 | Eleven bytes spell this word. Spaces and punctuation also cost bytes. | The standard encoding of each character |
| Lexical candidate | Each occurrence has an address. Several overlapping byte sequences can supply evidence for a following byte. | Observed bytes, supplied search limits and measured predictive gain |

The lexical candidate uses the last two views together. It can score a spelling without first finding it in a vocabulary. It also has a word view for retrieval. A single partition of the sentence would force each possible reading to accept the same boundaries.

## Run the demos

Run these Bash blocks in order from the repository root. No download of training data is needed. The ordinary model commands are unaffected. The new command uses its own fresh synthetic lesson and reports the revision it read.

### 1. Same spelling, different places

```bash
cargo build --locked --release -p qlm-cli
lex=target/release/qlm
tour=$(mktemp -d)
"$lex" tokenization demo "$tour/words.db" --stories 100 \
  --text $'Café\tCafé\n茶 🐦' --word flibberwock --view text
```

Look for the same identity prefix on the two copies of `Café`. Their half-open UTF-8 byte ranges are **[0, 5)** and **[6, 11)**. The tab and newline survive. The character 茶 occupies [12, 15) and the bird occupies [16, 20). A story occurrence includes its revision and story number. A probe uses the input digest and byte offsets. Neither spelling equality nor a display label identifies the occurrence on its own.

### 2. Inspect competing spans and withdraw one

```bash
"$lex" tokenization demo "$tour/overlap.db" --stories 100 \
  --text unhappiness --word flibberwock --withdraw un > "$tour/run.json"
python3 - "$tour/run.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["result"]
for s in r["spans"]:
    if s["start"] == 0:
        e = s["evidence"]
        print(repr(s["form"]), e["train"], e["checks"], e["gain"], e["contributes"])
x = r["intervention"]
assert x["status"] == "restored" and len(x["before"]) == 257
assert x["before"] != x["withdrawn"] and x["before"] == x["restored"]
print(r["audit"]["matched"])
PY
```

On this [ten-line fixture](../examples/data/vocabulary.txt) repeated ten times, `un` has 40 fit occurrences and 10 checks. Eight check predictions improve and two get worse. The net gain is about 14.725 bits. The longer `unhappiness` is recorded but stays out of the joint predictor. The shorter prefix improved prediction on these checks. This experiment establishes no meaning for a prefix and no relationship from `happi` to `happy`. Each check in `audit.witnesses` carries `context`, the text it sits in, so you can see that both worse checks are in `found`. Add `--view text` to list the ten checks in the terminal.

The intervention uses the **selected span itself** as the prediction prefix. It disables its contribution, reopens the graph, measures the complete distribution, restores the span and reopens again. The three revisions have different histories. The first and last distributions must match exactly. This CLI lesson changes one key. The [Rust API](api.md) can withdraw several keys together and preserve them across append. Withdrawal leaves the recorded evidence and `passes_screen` intact while switching `contributes` off. The CLI includes individual check witnesses for a selected key with up to 64 checks.

### 3. Reopen a revision and invent a word

```bash
saved=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["result"]["pin"])' "$tour/run.json")
"$lex" tokenization inspect "$tour/overlap.db" --pin "$saved" \
  --text "In the garden the little" --word flibberwock --view text
```

The text probe shows proposals for its own prefix. The separate invention probe places the new word twice in a short prompt ending in “Yesterday I saw a ”. Change `--word` and try again. No probe is added to the lesson.

* **Represent** means preserving exact observations and their locations.
* **Express** means a legal path can spell the word. The standalone spelling score includes a stop.
* **Retrieve and predict** are distinct. A route may propose a spelling that greedy generation never selects. The fixture can produce “happy bird.” even after seeing the invented word twice.
* **Understand** would require further tests, such as changing the referent and checking whether its consequences follow across new contexts.

### 4. Follow six recorded revisions

```bash
cargo run --quiet --locked --release -p qlm-api \
  --example tokenization -- snapshots "$tour/ladder.db" > "$tour/snapshots.json"
python3 - "$tour/snapshots.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["snapshots"]
assert [r["stories"] for r in rows] == [1, 10, 100, 1000, 10000, 100000]
for r in rows:
    print(r["stories"], r["pin"][:12], [c["span"] for c in r["candidates"] if c["contributes"]])
PY
```

The [Rust example](../crates/qlm-api/examples/tokenization.rs) appends to one repository and refits at each step. These are nested prefixes of ten cycling lines. They illustrate the mechanism and deliberately reuse text between fit and check. They cannot establish generalisation. Among the displayed keys, `un` first contributes at the 100-story snapshot and `ly` at 10,000. An absent key has insufficient fit evidence for a record. A recorded key can still have its contribution switched off. Each snapshot bounds when a decision was first seen.

### 5. Check the saved evidence and withdraw a word source

```bash
"$lex" tokenization verify "$tour/overlap.db" --pin "$saved" --view text
head=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["result"]["intervention"]["restored_pin"])' "$tour/run.json")
"$lex" tokenization sources "$tour/overlap.db" --pin "$head" \
  --withdraw prompt > "$tour/sources.json"
python3 - "$tour/sources.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["result"]
assert r["parent"] != r["pin"]
print([(s["name"], s["contributes"]) for s in r["sources"]])
PY
```

Opening a revision takes its stored evidence as stated. `verify` refits the saved stories and fails, naming the first difference, unless the stored counts, measurements and contributions equal the refit. Run it on any repository you did not fit yourself. Every other report says `"evidence": "stated"`. Only `verify` says `"replayed"`, for the revision it was given, and nothing in the repository records that a check ran.

The word half of the predictor is five named sources. `history-0` to `history-3` look up the partial word with that many preceding words. `prompt` repeats what followed the same address earlier in your own prefix. Each has a record in the graph with a measurement and a standing, and the contexts it counts are graph records too: each word context reached at least twice is a node with its byte and the counts of what followed it. `sources` lists them, and `--withdraw` or `--restore` publishes a new revision from the one you name. A change must name the latest revision of the repository. Step 2 withdrew and restored a span, so the latest revision is its `restored_pin`. An older pin is refused as a stale parent. Withdrawing a source leaves its measurement in place and stops its vote. Restoring it returns every probability exactly.

## What the screen decides

The first 80% of stories, rounded down, supply candidate byte suffixes of length 1–16 with at least four occurrences. On the remaining stories the learner compares the probability of the actual next byte or stop against an estimate from the shorter suffixes that passed the same screen. It sums the base-two logarithms of the probability ratios. The threshold is **at least two checks and more than one bit saved**. A common phrase can add almost nothing if its shorter ending already predicts the next byte well. Deployment uses counts from the whole lesson. Repeated checks from the same story need not be independent.

**The screen no longer decides which spans vote.** Every recorded span that has not been withdrawn takes part in the byte prediction, and interpolated Kneser-Ney weights decide how much each one counts: a span as long as the prefix and the rule allow uses its own counts, and every shorter one, which is usually every matching span, is weighted by its continuation counts and by the discount the longer ones released. The screen's result, `contributes`, still chooses the spans that propose whole words and the spans the controls compare. So the question to ask of a span in the prediction is how much it weighs, which its stated counts and continuation counts answer, and the way to remove its vote is to withdraw it.

**Fitted values.** The span half and the word half are blended log-linearly, with exponents fitted to data: two for each cell of a 16 × 16 table with at least 30 check events, so at most 512 numbers. They are fitted by eight steps of Newton's method on at most 2,000 check stories from the last fifth of the training stories, against a model counted on the first four fifths. No story outside the lesson is read, and no network is trained. Each value is a property of the `Blend` node in every revision, beside the number of events behind it, and `verify` fits them again and compares. The discounts, the story parameters, the sharpness of 1.5, the share of 0.1 of the linear blend and the other rule parameters are supplied, not fitted.

**How strong is this test?** All 64 uniform and all 64 frequency-skewed random corpora allowed at least one span to pass. Searching many candidates gives chance fluctuations many opportunities to pass. Passing reflects a local screening decision. See the [control results and reproduction commands](lexical-qualification.md) for the limits of that evidence.

The pinned graph contains ordered raw observations, the definition, evidence and permission. The lookup structures are disposable. A cold open builds the predictor from the saved evidence and rule as stated. A separate verification replays the stories and reports the first difference from a fresh fit. A byte key may cross word boundaries or cover part of a Unicode scalar. The demo shows matches only at complete scalar boundaries. Word hints use ASCII whitespace, with the partial word and up to three preceding words within a line. Each of these four history sources and the prompt repetition source is a named record in the graph with measured evidence and standing, listed under `sources` in the demo output. The historical lookup limit is 128 bytes. These bounds are supplied. The blend of word and span evidence is fitted, as described above.

Each prediction normalises legal UTF-8 continuations with a small positive floor. Outcomes 0–255 denote bytes. Outcome 256 ends a story and is unavailable inside an incomplete scalar. Full-text cost counts every byte, including spaces, plus one stop. The denominator is the original byte count. An empty story has a stop cost and no bits-per-byte value. Reaching a byte budget drops an incomplete final scalar and returns `ByteLimit`.

Proposals carry their sources, identity, prompt matches and pin. Their masses condition on a word starting after one space and include all legal endings. They cover only a shortlist and may sum to less than one. A matching prompt range alone cannot establish why a candidate won.

## What stays separate

[Foundation](model.md) remains the default model. The [lexical candidate](../crates/qlm-lexical/README.md) exercises the representation separately through [qlm-api](api.md). It has no learned candidate ranker, relational transfer, autonomous segmentation, morphology rules or neural features. It does not combine the default address programme with the byte predictor. See the [Workbench walkthrough](workbench.md#tokenization-lab) for the same experiment in SwiftUI.
