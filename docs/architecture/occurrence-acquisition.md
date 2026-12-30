# Occurrence acquisition development gate

The bounded occurrence read can be acquired over the live rows of an ordinary native
exact mixture. The raw-document CLI uses the same search with an empirical base. It admits no slot or semantic identity section. It makes no
claim about the frequency of useful semantic reads in an existing model.

## Reproduce with synthetic data

Run from the workspace root with a fresh output directory.

```sh
cargo test --locked -p qlm-cli --test occurrence
cargo test --locked -p qlm-block --lib fit::occurrence
cargo build --locked --release -p qlm-cli
d=$(mktemp -d)
for i in $(seq 1 12); do printf 'A x A x\nB y B y\n'; done > "$d/input"
target/release/qlm acquire "$d/input" "$d/model" "$d/ledger" 2026-12-20T00:00:00Z 32 64 4096 10000 31 200 20 10000
echo '{"prompt":"A x B y A","max_tokens":0,"distribution":true}' | target/release/qlm run "$d/model"
```

The eight limits bound documents, tokens per document, paths per observed prefix,
trials, rules, target positions including END, distinct observed symbols and input bytes.
All are required.

The library route is `qlm_api::acquisition` (example: `crates/qlm-api/examples/acquire_save.rs`).
`save` records its own entry point, `qlm_api::acquisition::save`, and the running program's sha256.
`before_save` loads the checkpoint that `save` would write: the same manifest and id, assembled by the
writer's own code and left unwritten. `Loaded::answer` then answers it as it answers the saved model after a
cold open. `crates/qlm-api/tests/acquire_save.rs` requires byte-identical answers and headers. A trial or rule limit reached before local exhaustion invalidates
the search. Keep the ledger even when incomplete. A successful fit records the
winner and stop separately. Protect the binary, corpus and checkpoint hashes.

## What the model learns

For the empirical configuration one UTF-8 line is one document. Case is preserved, ASCII punctuation is tokenized
individually, and ASCII whitespace separates words. The prior is an empirical
distribution mixed equally with a spelling prior. The spelling component reserves
half its mass for END and assigns a spelling of b bytes probability 0.5 × 2^(-9b).
Unused mass occupies a residual bucket. The ordinary F0 readout holds the log biases.
The residual bucket has no lexical identity and is not a valid trigger.

Each candidate addresses a query at one of eight recent positions and follows one
anonymous forward relation of distance one through eight from earlier matching
occurrences. Only destinations preceding the query contribute. The writer uses the
union of candidate distances for acquisition. The checkpoint retains the selected
addresses and emits only their distances on observation. Training observations
are immutable snapshots of the live prefix before each target. Candidate scoring
and execution share the same proposal and Selection arithmetic.

The search enumerates plain rules first. At each depth it compares the incumbent
and all single vetoes for the global minimum. Deletions are diagnostics. It then
searches all single additions conditioned on one of three recent observed words,
continuing from the best strict improvement without carrying the veto. Loss is
summed in bits, with the canonical count table and codec charges included once in
the objective. Strict comparison retains enumeration order on ties. The initial
rule, search order, four weight choices and stopping procedure are inductive biases.
The learned rules, activators, weights and veto live in the occurrence_read section.

The only scope is one observed token history. A witness records the actual query,
source, destination, activator and suppressor. Repeated paths to one destination
give it at most the strongest share. That is a hypothesis for overlapping paths.
It does not establish compatibility across latent interpretations. The engine owner
must compare alternatives before adopting it for general selection. No caller
supplies agreement, suppression or a winner.

## Evaluation boundary

Bind unfamiliar forms from the visible prefix once per document. Keep training
indices stable and map novel forms by spelling. The final two outputs are residual
and END. A prefix binding is valid for that prefix and continuations using its
vocabulary. To score an earlier prefix, bind only that prefix. Retain the emitted
vocabulary with every row. General streaming vocabulary growth and preservation
through the existing closed corpus and base reads remain open.

Capture and seal intact predictions in a separate process before any intervention.
The links field contains triples of distance, source handle and destination handle.
An edits array applies successive logged transactions in a new run of the prompt.
Each transaction has distance and changes, with source, old and new handles for
each link. A null new destination removes the link. A null old destination can
restore the original absent link. A control uses from and to. Check replay after
each operation. Compare distribution bits, links and witnesses on undo. Edit marks
and the log retain history.

The engine owner retains the independent research comparator until Delivery verifies
the negative control and positive acquisition, all misses, the separate active veto
and surviving paths, matched interventions, gapped and lag controls, and exact undo.
Only then remove the duplicate experimental execution route. The research comparator
and the Playground's experimental path cannot supply runtime state or decisions.

## Scope and evidence

Run `cargo test --locked -p qlm-block --test exact_memory_read acquired_read_composes`.
The fixture fits on a native F1 model with exact memory and a log-linear mixture.
The Rust API `fit::occurrence::fit_on` takes fitted parts, the upstream sections,
raw text and caller budgets. It observes the distribution immediately before
the occurrence operator on each normal session transition. This lets one
search score changing context distributions. The input row includes every
earlier stage and excludes the provisional occurrence proposal. The upstream
description is fixed across candidates and excluded from the incremental cost.

Append the resulting read as the terminal stage and persist through
`sections::write_native`. The fixture reloads that checkpoint, compares the
multi-sentence training loss bit for bit at the same 12-token limit, removes each read independently and requires both
to affect the same prediction. A sham leaves the prediction unchanged.
Redirecting one learned successor reduces its old outcome and increases its new
one. Undo restores all probability bits and each edited state passes replay.
The CLI and acquisition use `Read::allowance()` to bound the number of nodes
visited per token from the distinct addresses. Direct callers use
`session.with_allowance(read.allowance())` for that same budget. A smaller
allowance can refuse. Both paths still enforce the explicit token and path caps.

The [rule 9 register](status.md#occurrence-and-sequence-audit) tracks overlap
with dense copy. Both use the same gated copy proposal and Selection. Dense
copy requires a predecessor, scores immediate successors using projected
context and uses a running gate. The acquired policy also admits the first
source, earlier queries, editable non-adjacent destinations and conditional
vetoes. Summing repeated symbols before scaling by the gate changes rounding,
so the occurrence read retains separate terms through projection.

The WRRU-004-D growth protocol supplies the search biases for codec 1. Three bits
per axis select one of eight distances and eight recencies. A two-bit index selects
a probability in the checkpoint's four-entry decimal grid. The acquisition grid
starts at 0.25, 0.5, 0.75 and 0.875. Five bits bound the rule count to 31.
A trigger indexes one of three positions. The version 1 codec admits documents of up to
64 tokens. Graph paths keep ordered positions, with no word-size mask. Walks share a caller budget capped at 65,536 per prefix.
The reserved residual is named `<other>`. The byte spelling mass underflows at
120 bytes. The cap prevents integer overflow and a zero-mass novel form refuses.

The description charges 40 header bits plus eight per byte of a defined compact
count table. Count braces, commas, quoted UTF-8 keys with short escapes or
six-byte control escapes, colons and decimal counts. Each rule costs ten bits.
A veto costs seven bits before its condition. Each condition costs two bits plus
the ceiling of log2 of the observed symbol count. The charge is independent of
the checkpoint serializer.

Acquisition and ordinary prompts use TextLayer. Combined exact-memory models
use `sentences/1` and refuse unbound words before observation. The empirical
configuration declares `document/1` and binds novel forms in the visible prefix. Case and punctuation are significant. Explicit document
close contributes one END. This policy discards whitespace. Lossless source
attachment is still required before native-0b. Earlier draft checkpoints missing
the text policy or weight values are refused.

The [original sealed run](https://github.com/chrishayuk/qlm/pull/265) used 4e7783ea.
On its separate veto probe disabling only the veto restored rule 1's mass from
zero to one third. Rules 8 and 9 retained the same witnesses and masses. All 26
log probabilities changed and both sessions replayed exactly. This intervention
isolates the learned veto on that checkpoint. It does not test namesake binding.

## 20 December 2026 · Native relational acquisition

[The archived revision](https://github.com/chrishayuk/qlm/tree/archive/native-relational-acquisition-2026-12-20)
pins the implementation merged at 57839f59. The [fresh acquisition and cold execution](https://github.com/chrishayuk/qlm/pull/265#issuecomment-7892044024)
qualified a4041efd, which has the same file tree. Acquisition used the original
64 raw stories and explicit resource limits. A separate process loaded the
checkpoint and answered prompts without the training ledger or reference answers.

| WRRU-004-D development measure | Result |
|---|---|
| Search | 141,242 trials, winning trial 125,335 |
| Acquired policy | Nine rules, one veto |
| Original questions | 8/8 |
| Expected food outranked the paired alternative | 104/120 |
| Expected food was the unique top prediction over the whole vocabulary | 88/120 |
| Strict pairwise reversals after exchanging links | 88/120 |
| Relevant links removed | 56 pairwise wins and 8 ties |
| Unrelated edit, swap undo and removal undo | Exact restoration on all 120 cases for each control |

A pairwise win can still leave another symbol ahead of both foods. The two
88/120 counts measure different properties. The matched gapped control tied
the reference result, and several wording changes eliminated strict reversals.
These development cases cannot establish generalisation to new constructions.

[Delivery](https://github.com/chrishayuk/qlm/pull/265#issuecomment-7892139092)
checked 407 derivations and 340 answers against 3a44dbc3. Replay matched on
335 inputs and both revisions refused the same five prompts containing `+`.
The [guardian approval](https://github.com/chrishayuk/qlm/pull/265#issuecomment-7892164149)
covers bounded research. The empirical F0 result and the synthetic F1
composition test leave pretrained retention and transfer open. See the
[roadmap](../../ROADMAP.md) for the controls required before native-0b.
