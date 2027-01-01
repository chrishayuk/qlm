# qlm-lexical

Graph-native prototype of the QLM lexical observation, screening and probability mechanisms. The original Foundation model, its pins and its generation rules remain separate. This crate exposes Rust research interfaces. Runtime integration belongs to Foundation.

## Independent qualification

Start with the [benchmarks and reproduction guide](BENCHMARKS.md), the [public conformance fixtures](fixtures/README.md) and the [statistical protocol and results](STATISTICS.md). The current filter admits spans on independent noise, before and after the v3 change of comparator. `Evidence.passes_screen` records that local result. `Evidence.contributes` also requires the absence of a withdrawal. Neither establishes that the span will improve new predictions. Promotion remains blocked pending independent review.

## What survives a restart

Knotrail stores one ordered Story node per observation on branch `lexical`. NUL, CRLF, empty stories, exact Unicode spelling and duplicate observations survive. A revision, story ordinal and half-open byte range name an occurrence. Equal contents can occur at different addresses.

Each retained span has a stable identity and links to its own typed evidence, contribution decision and independently editable standing. The key holds the literal bytes of a suffix, which can be part of a Unicode scalar. Support, checks, gains and next-event counts are native properties. Evidence links to the observation set and shorter comparison context. The predictor records the fit boundary. Opening a pinned graph via Learn constructs the suffix predictor from those counts and links alone. Word and prompt lookup remains disposable. A model holds the observations once and is `Send + Sync`. Scoring and generation extend one prefix incrementally. `predict` is the stateless reference, and the two agree exactly. Only the suffix component has individual evidence and standing. The historical word and prompt votes derive directly from story and input text. They cannot yet be inspected or withdrawn as separate learned relationships.

## The graph is the authority

`Model::open` checks the schema, types, totals, ordering and reachability of a revision, then takes its stored evidence as stated. It does not refit. A Core commit that changes a key's counts, its contribution link or a parameter on the predictor node is an ordinary, reversible intervention. The next open predicts from the edited declarations. `Model::verify` refits the pinned stories under the pinned rule and refuses unless the marginal counts, inventory, every measurement and every contribution equal the stored declarations. It names the first difference. Standing is a decision and is not replayed. A caller that needs evidence to equal its observations calls `verify`. A fit and an append produce revisions that verify.

The predictor node declares every supplied parameter: the fit proportion and boundary, minimum fit and check support, gain threshold, longest key, smoothing pseudo-count, probability floor, span share of the joint prediction, number of word contexts, word lookup bound and the number of stories that measure a word source. `Model::rule` returns them. The fit, the predictor, the key audit, the replay and append all read these values from the graph. Each is bounded on open. A declared threshold describes how the evidence was measured. Editing it does not rescreen, and `verify` then reports the disagreement. Append refits under the parent's declared rule and republishes measurements from the observations, so an evidence edit does not survive append. Standing does. `Model::build` fits the standard values. `Model::build_ruled` fits a rule the caller supplies, bounded the same way, and the first fit must measure at the boundary its own proportion gives.

`Model::set_spans_with` atomically changes multiple keys under a current head check. It reads only the touched declarations. The changes persist across append, including when a span stops or starts passing the screen. Restoring a key removes its withdrawal. A failed screen still prevents its screened vote. Standing leaves observations, remeasurement and eligibility for the existing suffix search intact. These decisions confer no independent discovery grant.

Append checks the parent's structure, loads the repository once and refits the extended sequence once. It writes new stories and spans, changed measurements and changed contribution links. New members append in fourth-fit-occurrence order, shortest suffix first on ties. Existing standing links stay in place.

### Word and prompt sources

The word half of the predictor is five named sources, blended in order: `history-0` to `history-3` address the partial word with that many preceding whole words, and `prompt` repeats what followed the longest such address earlier in the same prefix. Each is a `WordSource` definition in the graph with a `SourceEvidence` node, a `Supplied` link and a standing link. `Model::sources` returns them. `Model::set_sources_with` permits or withdraws sources by name in one commit against the live head. A withdrawn source does not vote, restoring it returns every prediction exactly, and standing survives append.

A source's evidence is a measurement: counting only the fit stories, on up to 128 stories after the fit boundary, the bits it saves over the earlier sources in the word estimate alone. `verify` replays it. It does not decide whether the source votes. The sources are supplied, and the link says so. Their individual word-context counts are still computed from the Story nodes through a disposable index. They are not stored one node per context.

The definition is `lexical-native-v4/log2-libm-0.2.16`. Against v3 it adds the word sources, one rule parameter for their check stories and a new import identity. Predictions are unchanged from v3 while every source is permitted. Opening, verifying, appending and changing standing require the exact version. Keep earlier repositories with their original readers. Use `d91c5604` for native v3, `62d7ba49` for native v2, `6397b616` for the ordered native v1 writer, `7de8513a` for the experimental bulk writer that also used the v1 label, and `5d0161a4` for the earlier packed format. These writers produce different revisions. A refit under v4 does not carry over pins or withdrawals. See [v2 format tests and costs](../../scripts/qualify/native-lexical/BULK.md).

## Supplied structure and acquired evidence

ASCII whitespace defines the word view. The partial word and up to three preceding whole words provide historical addresses within the line, with a 128-byte historical lookup bound. Repetition in the supplied prefix can contribute a local vote. Word and byte-span computation coexist.

The first floor(0.8 × stories) observations propose overlapping byte suffixes of lengths 1 through 16 occurring at least four times. On the remaining stories each suffix competes with the estimate of the shorter suffixes that passed, which is the chain the predictor blends. A key that fails leaves that estimate unchanged for its extensions. Two or more checks and more than one bit of cumulative gain allow a key to contribute. Through v2 the comparator blended every shorter suffix, passing or not. The screen still uses fit counts only, and the predictor's word half and floor take no part in it. Deployment counts use the whole training population. No evaluation suffix is an input to the predictor.

`Model::audit` independently rebuilds one key's ordered held-out occurrence pairs from the observations, against the shorter suffixes the revision states as passing. It calls Learn's `qualify_scores` on centred log ratios to preserve the original arithmetic. It refuses if support, checked count or gain disagrees. An empty comparison is absent. A caller limit below the witness count or above 65,536 refuses the audit. This explicit audit scans the observations. It runs outside the fast acquisition path.

## Probability and expression

`predict` returns 256 bytes and one end-of-story event. It averages the historical plus local estimate with the contributing span estimate, floors legal outcomes by adding 1e-8 and normalises. Partial scalars permit only valid continuations. Every complete scalar boundary supports stopping. `score` sums negative base-two logarithms over every original byte and one stop. An empty story has stop cost and no bits-per-byte denominator.

`generate` returns only new text, greedy or reproducibly sampled. A byte limit discards any incomplete scalar without claiming a natural stop. `proposals` collects completed next forms from six greedy sources and up to five joint first-byte branches within 128 generated bytes. A path extending the prompt's last word is excluded. Equal spellings share a single conditional probability after one supplied space and a non-whitespace start, summing all whitespace endings and the stop. The shortlist is partial, sorted by spelling and never renormalised. An empty shortlist is possible even though full-text support is open. Source tags record proposing mechanisms. Prompt intervals are matching occurrences, not claims about which occurrence caused a vote. No five-gram, learned ranking, conditional selector, relational transfer or learned segmentation is included.

## Limits and checks

The 100,000-story demonstration repeats a small vocabulary. See [bulk publication](../../scripts/qualify/native-lexical/BULK.md) for natural training costs, deterministic source verification and the scope of edits on an already verified model.

Input bounds allow 1 to 100,000 observations, each at most 8,192 bytes, with at most 160 million bytes including one separator per story, 24 million words and 40 million trie nodes. Scoring and prediction prefixes are capped at 16,384 bytes. Proposal prompts reserve 128 bytes for replayable spelling lookahead, leaving 16,256 bytes. Generation is capped at 8,192 bytes and the combined prompt and budget at 16,384. Refusals are a typed `Error`: cancelled, budget, request, stale parent, unsupported definition, rejected revision or storage. The text of each is stable. The `_with` APIs take a cooperative cancellation predicate. Sorting, a single prediction, Core operations and publication are indivisible. The initial repository is created after the final cancellation check. Publication uses the Core branch head check.

A caller recovering from an interrupted edit can use `Model::open_head`. It checks the observed revision's structure before returning a model. Check its pin and full set of withdrawals before restoring. Another writer can still advance the head, in which case a stale edit fails. Core loads repository history before lexical limits apply. Use trusted, bounded repositories. Total history memory has no independent per-open cap.

Run from the workspace root.

```bash
cargo test --release --locked -p qlm-lexical
```

The independent oracle was recorded by `lexical_conformance_reference` at QLM research commit `a498dc74`. It checks 91 ordered 257-way rows, 36 spelling probabilities and their source masks on synthetic prompts. All 91 rows and 36 offers are unchanged under v3, although recorded gains on these stories do change. A separate test states the v3 screen naively, by enumerating every context from the raw stories, and requires every recorded support, check count, gain and decision to agree exactly. Tests also cover native properties, predictions caused by edited counts, contribution and rule parameters on the public path, replay verdicts, independent and simultaneous standing changes, append, malformed revisions and exact agreement between the incremental scorer and the stateless predictor. The synthetic cases measure implementation agreement only.
