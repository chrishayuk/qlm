# qlm-lexical

Graph-native prototype of the QLM lexical observation, screening and probability mechanisms. The original Foundation model, its pins and its generation rules remain separate. This crate exposes Rust research interfaces. Runtime integration belongs to Foundation.

## Independent qualification

Start with the [benchmarks and reproduction guide](BENCHMARKS.md), the [public conformance fixtures](fixtures/README.md) and the [statistical protocol and results](STATISTICS.md). The current filter admits spans on independent noise. `Evidence.passes_screen` records that local result. `Evidence.contributes` also requires the absence of a withdrawal. Neither establishes that the span will improve new predictions. Promotion remains blocked pending independent review.

## What survives a restart

Knotrail stores one ordered Story node per observation on branch `lexical`. NUL, CRLF, empty stories, exact Unicode spelling and duplicate observations survive. A revision, story ordinal and half-open byte range name an occurrence. Equal contents can occur at different addresses.

Each retained span has a stable identity and links to its own typed evidence, contribution decision and independently editable standing. The key holds the literal bytes of a suffix, which can be part of a Unicode scalar. Support, checks, gains and next-event counts are native properties. Evidence links to the observation set and shorter comparison context. The predictor records the fit boundary. Opening a pinned graph via Learn constructs the suffix predictor from those counts and links. An independent replay from observations may reject the graph. Its output never supplies the predictor. Word and prompt lookup remains disposable. Only the suffix component has individual evidence and standing. The historical word and prompt votes derive directly from story and input text. They cannot yet be inspected or withdrawn as separate learned relationships.

`Model::set_spans_with` atomically changes multiple keys under a current head check. The changes persist across append, including when a span stops or starts passing the screen. Restoring a key removes its withdrawal. A failed screen still prevents its screened vote. Standing leaves observations, remeasurement and eligibility for the existing suffix search intact. These decisions confer no independent discovery grant.

Append keeps full parent verification and refits the extended sequence. It writes new stories and spans, changed measurements and changed contribution links. New members append in fourth-fit-occurrence order, shortest suffix first on ties. Existing standing links stay in place. The original evidence digest is checked in tests only.

The definition is `lexical-native-v2/log2-libm-0.2.16`. This is a breaking change to the opt-in lexical inventory order and import identity. Opening, appending and changing standing require the exact version. Keep earlier repositories with their original readers. Use `6397b616` for the ordered native v1 writer, `7de8513a` for the experimental bulk writer that also used the v1 label, and `5d0161a4` for the earlier packed format. These writers produce different revisions. See [format tests and costs](../../scripts/qualify/native-lexical/BULK.md).

## Supplied structure and acquired evidence

ASCII whitespace defines the word view. The partial word and up to three preceding whole words provide historical addresses within the line, with a 128-byte historical lookup bound. Repetition in the supplied prefix can contribute a local vote. Word and byte-span computation coexist.

The first floor(0.8 × stories) observations propose overlapping byte suffixes of lengths 1 through 16 occurring at least four times. Each suffix competes with the shorter suffix estimates on the remaining stories. Two or more checks and more than one bit of cumulative gain allow a key to contribute. Deployment counts use the whole training population. No evaluation suffix is an input to the predictor.

`Model::audit` independently rebuilds one key's ordered held-out occurrence pairs from the observations. It calls Learn's `qualify_scores` on centred log ratios to preserve the original arithmetic. It refuses if support, checked count or gain disagrees. An empty comparison is absent. A caller limit below the witness count or above 65,536 refuses the audit. This explicit audit scans the observations. It runs outside the fast acquisition path.

## Probability and expression

`predict` returns 256 bytes and one end-of-story event. It averages the historical plus local estimate with the contributing span estimate, floors legal outcomes by adding 1e-8 and normalises. Partial scalars permit only valid continuations. Every complete scalar boundary supports stopping. `score` sums negative base-two logarithms over every original byte and one stop. An empty story has stop cost and no bits-per-byte denominator.

`generate` returns only new text, greedy or reproducibly sampled. A byte limit discards any incomplete scalar without claiming a natural stop. `proposals` collects completed next forms from six greedy sources and up to five joint first-byte branches within 128 generated bytes. A path extending the prompt's last word is excluded. Equal spellings share a single conditional probability after one supplied space and a non-whitespace start, summing all whitespace endings and the stop. The shortlist is partial, sorted by spelling and never renormalised. An empty shortlist is possible even though full-text support is open. Source tags record proposing mechanisms. Prompt intervals are matching occurrences, not claims about which occurrence caused a vote. No five-gram, learned ranking, conditional selector, relational transfer or learned segmentation is included.

## Limits and checks

The 100,000-story demonstration repeats a small vocabulary. See [bulk publication](../../scripts/qualify/native-lexical/BULK.md) for natural training costs, deterministic source verification and the scope of edits on an already verified model.

Input bounds allow 1 to 100,000 observations, each at most 8,192 bytes, with at most 160 million bytes including one separator per story, 24 million words and 40 million trie nodes. Scoring and prediction prefixes are capped at 16,384 bytes. Proposal prompts reserve 128 bytes for replayable spelling lookahead, leaving 16,256 bytes. Generation is capped at 8,192 bytes and the combined prompt and budget at 16,384. The `_with` APIs take a cooperative cancellation predicate. Sorting, a single prediction, Core operations and publication are indivisible. The initial repository is created after the final cancellation check. Publication uses the Core branch head check.

A caller recovering from an interrupted edit can use `Model::open_head`. It verifies the observed revision before returning a model. Check its pin and full set of withdrawals before restoring. Another writer can still advance the head, in which case a stale edit fails. Core loads repository history before lexical limits apply. Use trusted, bounded repositories. Total history memory has no independent per-open cap.

Run from the workspace root.

```bash
cargo test --release --locked -p qlm-lexical
```

The independent oracle was recorded by `lexical_conformance_reference` at QLM research commit `a498dc74`. It checks 91 ordered 257-way rows, 36 spelling probabilities and their source masks on synthetic prompts. Tests cover native properties, graph-driven predictions, independent and simultaneous intervention, append, malformed revisions and exact replay. The statistical screen is unchanged. The synthetic cases measure implementation agreement only.
