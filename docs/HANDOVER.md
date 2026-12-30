# Handover: the QLM engine at the Foundation 1A integrated baseline

Written for whoever continues the engine, on 30 December 2026. Qualified at `c43335667b9af34f2f52b85a4a65709fcb7b15b7`
(tag `baseline/foundation-1a-2026-12-30`); later commits change only documents: this file and
`docs/architecture/state-audit.md` (#477).

On a fresh clone at that commit (tree `9926fefb`, Rust 1.101.0, macOS arm64), Integration's run passed all 17 steps: 1,718
Rust tests passed with 5 ignored, and the 1,000 recorded answers replayed exactly in a new process (200 native,
`0329af43`; 800 composed, `36a9fcf3`). The nine registered fits gave the recorded models, and the 320 story scores are
byte-identical to the record.

## Ground rules

Read [AGENTS.md](../AGENTS.md) first: the ten rules, and the [principles](architecture/principles.md). In short:
- Knotrail **0.10.2**, released public API only (`scripts/architecture/knotrail_boundary.py` enforces it).
- Rust owns every model computation. Python only uses the engine.
- A saved model is a Knotrail graph revision. There is no other model format, and no loader for an older one.
- Retirement is deletion. No compatibility paths. Git and the `archive/*` tags keep history.
- The graph-native form comes before predictive quality ([owner, 30 December](architecture/state-audit.md#against-the-graph-native-directive)).
- Knotrail owns graph infrastructure wherever it can (owner, 30 December). Building the old QLM graph API, wrappers,
  parallel node, edge or revision stores, or private journals and indexes over Knotrail is not retirement. When an old
  interface blocks direct use, rewrite the consumer. Each migration reports what Knotrail now owns, what was deleted,
  what remains and why, lines deleted, added and moved, the runtime and memory change, and upstream gaps. The test: if
  Knotrail went away, QLM should lose its graph engine, not just a storage backend.
- Only the owner approves a PR (`QLM-ARCH APPROVE`). Guardian reviews, Integration lands. No agent posts an approval.

## Crates

| Crate | Owns |
|---|---|
| `qlm-alu` | Exact typed values and operations under caller-supplied limits |
| `qlm-program` | Program graphs, and the bounded machine that runs them |
| `qlm-synth` | Acquiring programs from examples by exact-execution search |
| `qlm-block` | The language model: the base model, the working graph (`state`, `reads`), the cycle, the composed reads (exact memory, occurrences, clauses, selected, slots, spelling, numeric read), saving and opening (`saved`), and fitting (`fit`) |
| `qlm-api` | The only model-facing dependency for Rust consumers |
| `qlm-cli` | The `qlm` command |
| `qlm-server` | `qlm serve` and `qlm rpc` |
| `qlm-python` | The Python package `qlm` |

The order of dependence is `qlm-alu` → `qlm-program` → `qlm-synth` → `qlm-block` → `qlm-api` → the interfaces. The
crates `qlm-wgraph`, `qlm-format`, `qlm-store`, `qlm-step` and `qlm-metrics` are gone. Production Rust went from 89,949
lines and 13 crates to 69,828 lines and 8 crates at the qualified revision. Counted per revision over `.rs` files under
`crates/*/src`, leaving out files and folders named `test`, `tests` or `*_tests`, everything from the first
`#[cfg(test)]` line directly followed by an inline `mod name {` block (a bare `#[cfg(test)] mod name;` is not a cut), blank lines and lines that start with `//`. The counting script is not in this repository; this is
its whole rule.

## Commands

Build: `cargo build --release -p qlm-cli`. `qlm --help` lists everything.

- **Fit** a base model: `qlm fit REQUEST OUT PROGRESS CREATED`. The request names its sources. `--plan` only checks them. The same
  command recounts a base ("parent") or fits a composed read over one ("task": `reuse_read`, `clause_read` or
  `selected_read`). See [CLI.md](CLI.md).
- **Acquire** a rules read from text: `qlm acquire CORPUS OUT LEDGER CREATED` with its ten bounds.
- **Open and run**: name a model `PATH` (its newest revision) or `PATH@REVISION`. `qlm run MODEL [FILE]` answers one
  JSON request per line. `qlm block …` and `qlm story …` run the base model alone.
- Python: `qlm` opens the same revisions. It never writes a model.

## Capabilities

| Capability | Fitted by a command | Saved, reopened, run | Notes |
|---|---|---|---|
| Base model, exact memory, mixture | yes, `qlm fit` | yes | |
| Reuse, clause and selected reads | yes, `qlm fit` with a task | yes | Their effect on ordinary text is measured in [dependence-on-text](architecture/dependence-on-text.md) |
| Rules read | yes, `qlm acquire` | yes | |
| Programs, graph calls | acquired by `qlm-synth` | yes | No delivered language model uses one |
| Slots, spelling, numeric read, copy step, evidence step | **no** (DB-96) | yes | Their learned numbers came from outside this engine. The only kept model with them holds the learned slots, spelling and numeric read of `97cd2d6f` over a base nobody fitted |

**Two milestones.** The first is this one, the integrated remediation baseline: main at the qualified revision named
at the top of this page, tagged `baseline/foundation-1a-2026-12-30`. The second, native computational architecture,
belongs to the runtime simplification session: the working graph on Knotrail's `ordered2`, no private rollback, direct
Knotrail use. It is measured against this baseline.

**Foundation 1A on Knotrail 0.10.2 is not yet native in the owner's sense.** QLM still owns the working graph's engine
in `crates/qlm-block/src/state`, and Knotrail serves as its component stores (see [Debt](#debt)). The session "Qlm-block
state graph machinery" owns that migration after this handover. Until it lands, nothing is added to `state::Graph`.

**DB-96 is open, and Foundation 1A is not complete while it is.** The owner decided on 30 December, in the engine session's
"Foundation 1A integration and handover" decision, that it is handled separately in the next engineering session. The
owner also suggested, not as part of that decision, that the next session review the architecture independently first. Each of the five runs, is saved
and reopens, but the engine cannot fit any of them. Where each lives in `crates/qlm-block/src`:

| Capability | Runs in | Saved and opened in | Meaning it is saved under |
|---|---|---|---|
| Slots | `slots/` (versions, transition, retention, deferred reads), `compose/slot_step.rs` | `saved/reads/slots.rs` | `slots/1`, step `qlm-block/slot-step/5` |
| Spelling | `spell/`, `compose/spell_step.rs` | `saved/reads/spelling.rs` | `spell/1`, step `qlm-block/spell-step/1` |
| Numeric read | `compose/numeric.rs`, `compose/numeric_config.rs`, `compose/numeric_step/` | `saved/reads/numeric/` (address, gate, lexicon, policy) | `numeric-read/2`, step `qlm-block/numeric-step/1` |
| Copy step | `copy_read/` | `saved/reads/steps.rs` | `steps/1`, read `qlm-block/copy-read/2` |
| Evidence step | `evidence_read/`, `compose/evidence.rs`, `compose/steps/` | `saved/reads/steps.rs` | `steps/1`, read `qlm-block/evidence-read/1`, mask `qlm-block/mask-evidence/1` |

What each depends on, and what a fit would have to supply, is in the [state audit](architecture/state-audit.md): its
class E rows are the choices inside these five that nothing yet states or fits (spelling priors, selection thresholds,
rule search limits, word classes). The fitting code that exists for the other parts is under `fit/`. The kept model with
them holds the learned slots, spelling and numeric read of `97cd2d6f` over a base nobody fitted: it qualifies opening and
running learned behaviour, not acquisition by this engine. DB-14, DB-15 and DB-16
(pooled operands and string role flags, word-keyed gates, cosine similarity and word-keyed counts) sit inside the numeric read and the slots, and the
owner's shortcut decisions below touch them.

## Models and data

The models and data are in the owner's archive, not in this repository. Each model is named by its revision id; the
checkpoint id is the name it had before saved models were Knotrail revisions. The SHA-256 is of the revision's
`model.qlm` file as archived on 30 December 2026.

| Model | Parts | Revision | Checkpoint | SHA-256 of `model.qlm` |
|---|---|---|---|---|
| native | exact memory | `71959c43d768260a799585eb2d3355e0e72c2d352760ab2ec542f015b0a41bcc` | `d551bac5…` | `ab660d5d…` |
| composed | exact memory, reuse, clause and selected reads | `2ff0742664d12906d761e4fd5cca8f630dfd38ffa9b9c85bd42ef7ce46d612a4` | `6148019a…` | `cfc2b2f4…` |
| reuse-400 | exact memory, reuse read | `855e6d3a7f8c8a86fad03b6b4455ca2f33c9bb58efba0ba14d8ab274865fd9d4` | `d6450da1…` | `0aafd52e…` |
| clause-W | exact memory, reuse and clause reads | `950d43c334d39b25a594753723041156ce27380a52095ea514998932c4e3e015` | `e9bfe7cf…` | `a41931b7…` |
| mixed | exact memory, reuse, clause and selected reads | `f81f202e36caf8278be5a953824e5389ed14838b82ea8b5e364f93d01cd81e40` | `6f5f0a63…` | `4c4a4b52…` |
| `97cd2d6f` over a stand-in base | learned slots, spelling and numeric read; exact memory | `a9559cb0fede7177e4547f7dab9c2537d9674549b477270bb7275a58595ef866` | `97cd2d6f…` | `219740fb…` |

- `tests/release/frozen.py` replays the 1,000 recorded answers: 200 of native and 800 of composed, warm and in a new
  process, by their recorded digests.
- The `97cd2d6f` model holds the learned slots, spelling and numeric read of `97cd2d6f` over a base nobody fitted. Its
  80 recorded answers show persistence, not quality ([persistence](architecture/persistence.md)). Never report it as
  "NR7 reproduced".
- The archive also holds the held-out capability families of 22 December. They are for evaluation only, and each is
  measured once per registered protocol.
- The protocol for the exact-memory ablation (item 5 below) is in the archive. Guardian accepted it. It is not yet fixed
  by a commit, and nothing has been run.
- The texts the stories of the dependence page came from are q-lm's `data/ts/dev.txt`.

## Qualification

- `make qualify`: format, clippy, Rust and Python tests, and the architecture rules.
- `tests/release/README.md` lists every command of a release run: the release tests, `story.sh` (320 story scores),
  `frozen.py` (1,000 answers, warm and in a new process), `refits.py` (the nine registered fits), and the graph
  dependence script.
- CI runs `.github/workflows/{rust,python,architecture}.yml`. `guardian-review` fails until the owner approves.
- A single command that runs everything was asked for in Stage 1. It is not written yet.

## Debt

- **The working graph's engine is still QLM's.** `crates/qlm-block/src/state` keeps its own `Graph`, nodes and `NodeId`,
  journal and undo, regions and `Remap`, and difference and validation, with Knotrail as its component stores (Guardian's
  baseline of `d42ab27b`, read by the owner). By the owner's test, QLM would lose storage, not its graph engine, if
  Knotrail went. The runtime simplification session owns the plan and its PRs. Until it lands, add nothing to
  `state::Graph`, its journal or its regions, the shortcut items included. New code uses Knotrail's types directly, or
  says why it cannot. A change there is agreed with that session and Guardian first.
- **Engineering:** [status.md](architecture/status.md#debt-burndown-register) (the DB rows) and the
  [state audit](architecture/state-audit.md) (what a model and a session keep, by class A to F).
- **Behavioural obligations:** 32 of 43 are open ([completion.md](architecture/completion.md)). Guardian's assessment
  of #475 records B5.9 (copy provenance) as met; a later PR brings the count to 31.
- **Graph implementations:** 45 of 71 remain ([inventory](architecture/graph-implementations.md)).
- **Scientific:** DB-14 (pooled operands and string role flags), DB-15 (word-keyed numeric gates) and DB-16 (cosine
  similarity and word-keyed continuation counts). They are
  listed with the owner's decisions in the state audit.
- **Upstream (Knotrail):** U-1 to U-7. These include Windows saving (knotrail#163; the engine cannot save on Windows) and
  the cost of identity (knotrail#164). A candidate eighth, found by the runtime simplification session and not yet
  filed: `ordered2` has no public way to drop old history, so a working graph of 4,000 words holds 37 MB.

## Owner decisions made, and not yet carried out

The owner's decision of 30 December on the [shortcut list](architecture/state-audit.md#against-the-graph-native-directive):
- **Authorised, one PR each:** items 2, 3, 4, 6, 8 and 9. Each PR states six things: engineering deleted, scientific
  policy retired, policy made explicit but still supplied, remaining implicit knowledge, measured change, and
  unmeasured risk.
- **Item 3** is started, unfinished, on `engine/stored-class` (below). The others are not started.
- **Item 5, the exact memory:** to be ablated under the protocol above, then recommended on.
- **Deferred:** item 1 waits for DB-96. Items 2b and 7 are to be investigated.

## Questions still open for the owner

- DB-87: `ScoredGoal`, `TypeGoal`, `CapabilityAddress::cycle_scorer`, and the slot history queries.
- DB-101: whether any release may ship while Windows cannot save.

## Work not on main

A separate session, "Qlm-block state graph machinery", owns the second milestone, apart from Foundation 1A: the working
graph as a Knotrail `ordered2` store and its commit, with `state/` deleted, not repaired. Its PRs are its own.

| Branch | State |
|---|---|
| `engine/stored-class` | Item 3, **unfinished, does not build**. No PR |
| `docs/declared-features` | Archive of the declared-features design (closed #400) |
| `archive/unreached-capabilities-2026-12-30` | Archive of deleted capabilities |

Other agents' experimental branches and worktrees are theirs. Do not change them.
