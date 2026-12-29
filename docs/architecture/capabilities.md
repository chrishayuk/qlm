# Capabilities

A capability is **executable knowledge**: a program graph that QLM acquired from examples. It is stored by content
identity, verified, composed and merged. Capabilities are first-class objects of the model graph, addressable from
language and executed over the working graph's state. They are not an attached symbolic subsystem.

| part | mechanism | where | evidence |
|---|---|---|---|
| substrate | exact values, registers and memory, bounded steps | `qlm-alu`, `qlm_program::{store, step}` | Rust/Python parity: 1,640/1,640 outcomes |
| representation | program graphs: control flow, registers, calls | `qlm-program::graph` | |
| execution | the exact executor; call memory as a qualified fast path | `qlm_program::exec`, `qlm-synth::cache` | call memory 5–9× faster, outcomes identical |
| acquisition | exact-execution graph search, counterexample refinement, Occam order; the term stage (bottom-up, observational dedup); staged search on one budget. One request path (`qlm_synth::json::run_request`) behind the `qlm-synth` binary and, in-process, `qlm.capabilities.acquire` / `merge` | `qlm-synth`, `qlm-python` | 10/10 tasks found 5/5; sealed acquisition 8/10; in-process results equal the binary's (`tests/run_request.rs`, `python/tests/test_acquire.py`) |
| promotion and composition | an acquired graph becomes one instruction (`dst := L(a, b)`), and later acquisitions call it | `qlm-program`, `qlm-synth` | factorial through promotion 5/5 against controls 0/5 |
| promotion of a cycle template | an invoke-only derivation template compiled into ONE program (a `Call` per step by content id, by the term stage's lowering), verified by execution on the caller's cases (a functional test), admitted with provenance Acquired, composed from the step ids and the template id; reused as one invoke step | `qlm_synth::compose` (`from_template`; JSON `promote`); Python `qlm.capabilities.promote_template` | triangular composed by the cycle in three steps, promoted, then reached in one (Rust and Python) |
| identity | SHA-256 of the canonical form (`qlm-program/1` semantics) | `qlm_program::capability` | 2,000 disguised programs given one id |
| merging | libraries merge losslessly by identity; merged libraries solve tasks neither solves alone | `qlm_program::capability::Library` | M3: scale 5/5, far 4/5 against 0/5 alone |
| verification | exact replay; formal proofs | `qlm_program::step` replay; Lean (research layer) | 9 programs proved |
| execution modes | every call labelled supplied / acquired / verified / unverified-native, or refused and counted; one vocabulary with the working graph's provenance (`qlm_block::labelled::provenance`) | `qlm_program::modes`; Python `qlm.capabilities.ModeExecutor`, `EXECUTION_MODES` | MID exec-limits fixture: 495 calls under five orders, every mode, value and report identical (Rust and through the binding) |
| in the model | the library is part of the checkpoint: section `capabilities/1`, the canonical store form, every content id verified on load (a tampered capability is refused). The numeric read names capabilities by id; they resolve against it. A composed session writes one Capability node per capability into its document graph, `ModelRef` = the content id, and `ModelLibrary::resolve` turns a `ModelRef` back into the operation. Python: `qlm.load(path).capabilities`, `qlm.block.write_sections(..., capabilities=)` | `qlm_block::sections` (`capabilities`), `qlm_block::ModelLibrary` | `crates/qlm-block/tests/checkpoint_capabilities.rs`: a checkpoint-loaded session derives 7 = arithmetic.add(3, 4) with only SUB in the ALU, its Result node Acquired with the capability's id |
| import | an exported library inserted unchanged into the content-addressed store; names, types and provenance kept beside it | `qlm_synth::import` | MID-CURRICULUM-001: 42 capabilities; 1,320 calls identical from store and export, 1,279 of them values (the 41 refusals are out-of-domain inputs, refused identically) |
| use over the working graph | addressed, filtered, bound, executed and written as Result nodes | `qlm_block::invoke` | engine tests; G3 |
| use in inference | `invoke::Invocable` in derivations; Result nodes carry `ModelRef(id)` and mode Acquired; a checkpoint's `numeric_read` names them by id | `qlm_block::quantity`, `qlm_block::compose` | the acquired add derives what the ALU add derives, item for item |

**Lifecycle: acquire → compose → verify (functional) → promote → reuse** ([cycle.md](cycle.md#promotion-from-a-template-to-a-capability-r12)).
A capability is acquired from examples or imported; the cycle composes capabilities into a derivation; the
derivation's template is compiled into one program and executed on the caller's cases; if every case matches it is
promoted into the library; later cycles call it as one step.

**Functional test is not formal verification.** A promotion's `VerificationRecord` says "functional test (caller
cases)": the program gave the caller's expected outputs on those cases (their number, the caller's domain statement
and the case-set hash are recorded). It proves nothing beyond them. Formal verification (proofs, research-layer Lean)
is a separate kind of evidence and is never recorded under that label; the engine has no exhaustive mode. Cases are
the caller's, from its own reference; the engine never derives them from evaluation items.

**Provenance of promoted capabilities** is kept beside the content-addressed store (as an import's names and sources
are): never part of an identity, so an identical program reached by two routes is one capability. It records the
template id AND the hash of the constant values (`constants`): a template id is relative to its constants, so
`add(x, c0)` over `[1]` and over `[2]` share it. A checkpoint persists it in the `capabilities/1` section's optional
`provenance` map, outside the content ids ([SECTIONS.md](../SECTIONS.md)); a fitted capability address persists as
the `capability-address/1` section.

**Rules**
- A capability's identity is its content hash. Names are for people.
- The canonical library format is `qlm_program::capability::Library`; its JSON store form
  (`{"capabilities": {ID: ...}, "ids": [...]}`), and the program and operation forms it is built on, are
  `qlm_program::capability::json` (one implementation). The checkpoint section `capabilities/1` is that store form.
  The other formats (synth JSON for requests and results, curriculum exports, research pickles) are interchange
  formats, not stores; the synth and export forms read and write programs through it.
- **Addressing over Capability nodes** (`qlm_block::capability_address`). Which capability the next step calls is a
  read of the working graph:
  - *candidates*: the Capability nodes, each resolved to its operation through the checkpoint's library
    (`capability_candidates`; a node the library does not hold is refused; a program the invoke step cannot call,
    such as one reading memory, is named in `not_callable`);
  - *features*: named families read from the graph and the partial derivation (inputs' count and relations,
    constants' count, the typed state, the goal's kind and declared type (an allow-list of goal attributes,
    `GOAL_ATTRIBUTES`; any other goal attribute, such as `value`, is never read), depth, previous op, what it read, its Result's
    relations), index-free and value-free; the family list is data, recorded in the table;
  - *scorer*: `CapabilityAddress`, counted P(capability | features) (naive Bayes, add-α smoothing given explicitly;
    class A), fitted by `fit_capability_address(records, smoothing, families)` from records of successful
    derivations (`records_from_chain` over the cycle's Accepted chains, or `records_from_steps` over supplied
    traces). Deterministic and content-addressed (`content_id`, a checked JSON form with its id);
  - *selection*: the scores enter `InvokeTransform` (`cycle_scorer`) or `invoke_step` (`score_graph`), which keep the
    `top_caps` best and weight the candidates; `CapabilityNodes` is the same scorer as an `Address`. The caller-vector
    path is unchanged.
  - *evidence* (engine tests on MID-CURRICULUM-001's library, 32 callable candidates, `tests/capability_address.rs`):
    fitted from 471 steps of the Accepted chains of 8 two-step training programs, the capability each held-out
    derivation used ranks 4.8 on held-out inputs of the same programs (uniform 16.5; top-3 0.61 against 0.47 with
    the input families alone) and 7.2 on 4 held-out programs (top-3 0.49 against 0.25). Under `top_caps` 3 and beam
    16, the fitted scorer reaches 4 of 16 held-out items, a uniform address none. These are engine tests, not research
    claims. Naive Bayes counts correlated families (depth, `state:results`, `prev:none`) as independent evidence; by
    mean rank the full family set is no better than the input families (4.8 against 4.6).
  - *persisted* as the checkpoint section `capability-address/1` beside `capabilities/1` (its JSON form, content id
    verified on load; [SECTIONS.md](../SECTIONS.md)). *Not yet*: the composed session does not use it; the numeric
    read still offers its configured list.
- A capability is applied only inside its validated domain and within caller-stated bounds. **The domain half is not
  enforced everywhere yet** (below).
- Capability selection at inference never uses gold answers ([addressing.md](addressing.md)).

## Validated domains: built in part

An acquired program is known to be right only on the inputs it was tested on. The acquired multiplication is right on every pair from 0 to 200
and returns 0 for -3 x 4, with no error (measured by mid-training, 12 December 2026).

**What is checked today** (main dd57017, 13 December 2026)

| call | check |
|---|---|
| the numeric read of a composition whose checkpoint has an `execution_contracts` section | each capability it offers runs under its contract (`execution-contract/1`, #110 to #114): argument and result boxes and limits, nested calls included, in the one executor (`qlm_program::exec` with a guard). A capability the section gives no contract is refused when the composition is built; it never runs on a declared domain instead. The session record says "checked" with the contract ids |
| the numeric read of a composition without that section | the coarse caller-declared `qlm_block::Domain` (`non_negative_integers` or `any`); the record says "unchecked" |
| the cycle driver and `invoke` | the coarse `qlm_block::Domain` only: **not under contracts** |
| the supplied arithmetic operations | not under contracts (there is no acquired-only mode yet) |
| `Library.call`, `ModeExecutor` | none, except the bounds stated with a proof (`modes::Proof`, mode `verified`) |

A call's outcome is one of: success, no contract, malformed, outside domain, undefined (reserved), exhausted (the limit
named), failed. Logical cost (what a call is charged) and executed cost (steps run) are kept apart; only successes are
remembered, and a remembered result is used only if the call would also pass every limit in force. Contracts and
evidence are a checkpoint section (`execution_contracts/1`); a contract present is not thereby qualified. Shared
conformance cases, part A (52 records, 22 calls, generated independently in Python) are checked by the engine's tests
and are for LARQL/VINDEX too; part B (limits, nested refusals, remembered results) is not written. The evidence
record (`execution-evidence/1`) is proposed, not agreed.

A promotion's `VerificationRecord.domain` is text for people; nothing reads it.

**The requirement** (owner, 12 December 2026). It is mandatory before a delivered model contains acquired programs:
- one versioned domain form, as small as the evidence needs, with the same meaning in QLM and LARQL/VINDEX and shared conformance fixtures;
- checked where a program executes, so composition, nested calls and remembered results cannot go round it;
- an unknown domain never means "any input";
- a wider domain needs new evidence, and a functional test is never recorded as a proof;
- a refusal says why: outside the domain, resources exhausted, undefined operation, or failed execution;
- an acquired-only run never falls back to a supplied or native operation.

The domain is kept beside the content id and is not part of it. The owner approved the joint design (execution contract
version 1) before it was implemented.

### Promotion of an acquired program (S2.2e-4)

A compiled template and a supplied acquisition result enter the same canonicalisation, verification and
admission code in `qlm_synth::compose`. Verification calls `qlm_program::exec` for every caller case.
A failure leaves the library unchanged. The case set is identified by content and the check is functional.
The acquisition request id, search kind, search budget, steps used, domain and claim are caller statements.
The engine records its own verification bounds, case count and work. The record id covers this information
and the capability id. An existing library record is kept on re-admission.

In Python, `qlm.capabilities.promote_program(entry, library, cases, acquisition=..., domain=..., work=...,
store_bits=..., result_bits=..., work_bits=..., max_steps=...)` takes operation JSON text and an acquisition
dictionary with `request` (hex content id), `search`, `steps`, `max_steps` and `claim`.
`qlm.block.write_sections(..., replace=True, numeric_read=read, capabilities=library)` takes the inner
`config.numeric_read.read` object. Without a supplied library, ids resolve against the parent's library.
The parent provides the other numeric data. A new operation symbol also needs compatible read templates
and policy parameters. Merely admitting an operation establishes no selection or prediction claim.

This capability change uses the model library and working graph, existing addressing and selection, and
the common executor. It introduces no learning, task-specific dispatch or additional state store.
