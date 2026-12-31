# Training

This page covers the default `qlm-foundation/2` learner. See [tokenization](tokenization.md) for the opt-in lexical candidate, its separate graph schema and limits.

One story is one UTF-8 line by default. Use `--format nul` for stories containing newlines. Keep line boundaries, spelling, case and punctuation. A path for a new model must be unused. Pin a writer to its current parent before appending. A stale writer is refused. The model retains old revisions and learns again on the expanded observations.

The current scientific implementation accepts 100 through 10,000 stories in groups of twenty. A continuation adds whole groups. This input budget stays unchanged when storing each story individually. Supply budgets for stories, tokens, generated steps and returned observations. The engine also refuses groups over 65,000 bytes including separators, individual lines over 2,048 tokens and excessive form counts. It refuses a lesson with no qualified first address. See [the quick start](../README.md) for a complete example and [CLI](cli.md) for arguments.

## Training provenance

Keep the JSON result of each successful `fit` and `append` alongside the model. Starting in 0.2.3, `result.training` records the Foundation package version and the first-address rule, `prefix-frequency-v1`. The same result contains the revision pin and input digest. An append names its parent and requalifies the first address on the retained opening stories. Keep the whole chain of receipts.

The [qualification rule](learning.md) changed from comparing with uniform guessing in 0.2.2 to comparing with observed word frequencies. The inference contract remains `qlm-foundation/2`. On reopen, `info.version` identifies the reader. In [format 3](model.md), the pinned graph records the first-address rule, trainer version and partition boundaries. Match the pin to the receipt for the input digest and external run history. A commit identifies content without certifying who trained it.

## TinyStories

Prepare the roneneldan/TinyStories snapshot `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` without lowercasing or changing line breaks. Each file below joins UTF-8 stories using one zero byte, with no trailing separator. Training uses the first 10,000 training stories. The original panel uses validation indices 100 through 199, the second 18000 through 18099. Keep all targets after the first token in each line.

Use the frozen partition digests in [benchmarks](benchmarks.md). For a single fit on the full training prefix, use `fit` with `--format nul`. The qualification driver also reproduces progressive training on 100, 1,000 and 10,000 stories in separate processes. The first 60 stories must remain fixed to compare output identities. A new ordering or preprocessing convention changes the experiment.

Retain the repository and companion packs together. Always keep the pin, ordered population digest, budgets, seed and version alongside reported scores.
