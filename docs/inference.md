# Inference

This page covers the default Foundation 1 learner. See [tokenization](tokenization.md) for the opt-in Foundation 2 lexical candidate, its separate graph schema and limits.

Each step begins with the last observed form and any additional qualified addresses. Each distinct destination admitted by the allocation policy adds a vote for its outcome. A direct read can exclude local matches. Joint reads admit historical and local matches. Exact input identity can survive output pooling. A known form retains case and attached punctuation. All other target forms share index zero, `<UNK>`.

The background interpolates a uniform distribution with empirical counts smoothed by 0.1. Each supported operation mixes the preceding distribution with its normalized votes. A nonnegative coefficient is a fixed weight. A negative coefficient encodes the adaptive weight `n / (n + abs(coefficient) * distinct)`, where `n` is the number of votes and `distinct` counts represented outcomes. Empty support leaves the preceding distribution intact. The 10k fit chose empirical background, adaptive coefficients of −1 and −2 for the direct and joint operations, then a fixed 0.25 for the third address. Local and historical observations can both vote.

Rank is descending mass, breaking exact ties by original outcome order. A seed selects deterministic sampling. Without one, generation is greedy. Each step appends a space and the selected form. Drawing unknown ends generation without inventing a word. There is no sentence-end outcome.

A newline ends a window. Earlier lines of the same prompt remain available as local evidence. Only the final line supplies prompt operands, including when it is empty. Witness prompt slots count tokens across the whole prompt. Source slots are relative to their line. The Runtime reports this behavior as `qlm-foundation/2`.

The prepared lookup is derived from a pinned graph. Requests on one handle reuse it. Cold loading and full training are separate costs. The [reference tests](../crates/qlm-foundation/src/tests.rs) compare accelerated and linear distributions and ordered uses. See [inspection](inspection.md) for a reversible intervention.
