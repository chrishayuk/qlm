# Declared composition over observed graph references

This opt-in language checkpoint uses two required features, `capabilities/1`
and `graph-calls/1`. It connects existing program IDs to typed uses in a
composed session. The wiring is supplied. It is neither acquired by this
change nor evidence that the language model learned a scheduling strategy.
Use this contract only for the bounded observation and response protocol
below. A plain invocation still rejects memory, as does an unsupported view.

## Reproduce with one executable

From the repository root, build once with
`cargo build --locked --release -p qlm-cli`. The small frozen model in
`crates/qlm-block/tests/fixtures/graph_calls/join` contains a word model,
a vocabulary, the library and the declaration. No Python or server is needed.

```sh
ck=crates/qlm-block/tests/fixtures/graph_calls/join
target/release/qlm rpc "$ck" --max-tokens 128 <<'JSON'
{"jsonrpc":"2.0","id":1,"method":"model.info"}
{"jsonrpc":"2.0","id":2,"method":"session.open","params":{"prompt":"B holds D . A holds B . final A holds","max_tokens":0}}
{"jsonrpc":"2.0","id":3,"method":"graph.invocations","params":{"session":1,"max_reads":100000,"max_scratch":4096,"max_evidence_bytes":100000}}
{"jsonrpc":"2.0","id":4,"method":"session.open","params":{"prompt":"B holds D . A holds B . final A holds D F","max_tokens":0}}
{"jsonrpc":"2.0","id":5,"method":"graph.invocations","params":{"session":2,"max_reads":100000,"max_scratch":4096,"max_evidence_bytes":100000}}
{"jsonrpc":"2.0","id":6,"method":"session.open","params":{"prompt":"B holds D . A holds B . final A holds D F F C","max_tokens":1,"distribution":true}}
{"jsonrpc":"2.0","id":7,"method":"graph.invocations","params":{"session":3,"max_reads":100000,"max_scratch":4096,"max_evidence_bytes":100000}}
{"jsonrpc":"2.0","id":8,"method":"session.replay","params":{"session":3}}
JSON
```

Each open reconstructs the complete ordered prefix in a new session. The
first prefix needs a link on the occurrence for D. The second resolves that
link, wakes its consumers and needs a link on F. The final observation
resolves the second wait. The two results contribute to a join and column
8 wins. The former sessions now refuse inspection. The in-process tests
also append each word to a single session and compare with cold replay.

Run `cargo test -p qlm-block --test graph_calls`,
`cargo test -p qlm-api --test invocations` and
`cargo test -p qlm-program --test projected`. The controls keep the
program library, vocabulary and base fixed. Reversing the physical
declaration order with consistent edge remapping preserves the normalized
use history. Rewiring the operands changes the computation. Cyclic or
disconnected calls refuse admission.

## Model and session contract

* Each use names an immutable program, ordered sources, a view, an output
  and numerical limits. Resolve dependencies from the output and optional
  predicate and alternate sink. The template traversal rejects disconnected
  nodes, cycles and illegal references. An input appearing twice keeps
  both operand slots. Model identity and normalized use identity have
  different purposes. Reordering storage can change a checkpoint ID.
* A declared marker and relative offsets determine the opening. Directed
  fields on the sealed observed prefix identify eligible keys, predicate
  occurrences and targets. A read cannot see future observations. No
  eligible opening, multiple eligible targets, an invalid predicate or
  an incomplete source cannot silently choose an alternative. An explicit
  stop policy can terminate a later lookup at its existing query.
* Later observations arrive as declared ordered pairs. Link and payload
  transports must canonicalize to one unconditional, halting LOAD.
  A missing link writes a pending use with its producer and address.
  Materialization uses the ordinary executor. A relevant identity update
  can wake several consumers, including a second dependent wait. A
  checkpoint or RPC client cannot supply a saved register file or resume
  counter. Revision pins, ordered loads and original attempts stay on the
  document. Only the selected sink contributes to the ordinary prediction.
* The domain is integer and graph node. At most six uses, 24 document
  positions including generated output, 256 vocabulary entries and one
  emitted word are supported. Each use has a declared work bound of at
  most eight instructions across a wait and retry. A flat call is bounded
  by its intrinsic allowance, a caller work budget and explicit result,
  work, store and trace bit limits. A transported value must itself fit
  the declared result width. The exact admission rules are in
  [wiring](../../crates/qlm-block/src/invoke/scoped/wiring.rs) and
  [contract](../../crates/qlm-block/src/invoke/scoped/contract.rs).
* Branching requires a binary result. A guarded arm must depend on the
  links that enable its predicate. Independent control-only wakes, nested
  subprogram frames, writable memory and mixing these views with another
  model section are outside this contract. An inspection of a waiting
  prefix may show the ordinary word distribution. That does not license
  committing an output before the graph is ready.

## Inspection and replay

Use `model.info` for the effective document cap. `graph.explain` reports
the contribution at a position. `graph.invocations` reports attempts in
use order and chronological order within a use, including historical waits.
A blocked attempt is historical evidence. `status.demands` identifies the
live waits. `dependencies_current` lists completed nodes with eligible
dependencies at inspection time. It does not imply selection. Inspect the sink evidence for that.

Inspection has a separate caller account. `max_reads` limits charged
lookups and edge visits. `max_scratch` limits logical temporary graph
values. `max_evidence_bytes` limits the compact UTF-8 serialization of the
evidence object, excluding the JSON-RPC envelope and the counters. The engine
counts the fixed fields and the empty calls array before traversing calls.
It then counts each completed call and its separator before visiting the
next call. Traversal stops at the first exhausted limit. If several limits
are too small, a byte refusal can precede a later read or scratch refusal.
The current call can still require more memory than its encoded size.
These limits do not bound heap allocation or resident memory. A refusal returns no partial report and cannot
change the session. The evidence cannot authenticate arbitrary external
writers or stand in for a resumable session image.

Replay needs the exact checkpoint, selected policy, budgets, ordered input
and committed transitions. A distribution, current graph summary or pending
address alone is insufficient. Store the model and session history
separately. A storage index is disposable only if reconstruction preserves
occurrence and dependency identity, operand order, revision pins, numerical
policy, refusal and replay.

## Saving a declaration

Use `qlm_block::invoke::scoped::language::write_composition` with an
existing capability-only checkpoint or a verified graph composition, the
complete declaration, a fresh destination and a creation time. It keeps
the parent and its arrays intact. The new model binds the source ID,
manifest digest, engine revision and canonical library identity. Open the
new checkpoint before invocation. A generic section replacement must not
silently change the provenance of this model. Source receipts are
consistency checks, not signatures. Historical research declarations
require an explicit conversion and new identity. No change is made to
their recorded numerical or execution semantics on load.

## Remaining acceptance criteria

Engine owns the current bounded observation protocol. Replace it only
when a shared model-declared binding can reproduce its causal, identity,
resource and cold-replay controls without specialized opening or delivery
logic. Keep MIGRATE-026 as a negative control. The additional pairs in
the positive control supply additional evidence. No claim is made about
solving the original problem with the stock 64 addresses. No #322
obligation is retired here.
