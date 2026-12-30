# QLM architecture

> **QLM learns representations, relationships and executable transformations. It addresses and applies those
> transformations over a working graph to produce predictions.**

[Public API and computational authority](principles.md#public-api-and-computational-authority)
apply to every consumer. See the [independent review criteria](guardian.md#computational-authority)
and [Engine acceptance fixtures](engine-requirements.md).

Start with the [roadmap](../../ROADMAP.md), [current implementation status](status.md)
and [native acquisition example](occurrence-acquisition.md). The engine can learn
and reload bounded occurrence procedures. Many ordinary predictions still rely on
words and statistical rows. The diagram describes the target architecture.

```
                 ┌──────────────────────────── MODEL GRAPH (immutable, content-addressed, mergeable) ───────────────────────────┐
                 │ representations · statistical transitions · address scorers · capabilities (program graphs) · effects · readout │
                 └───────────────▲───────────────────────────────────────────────┬──────────────────────────────────────────────┘
          pre-training builds it │ mid-training extends it (acquire, verify, merge)│ inference reads it
                                 │                                               ▼
 text ──► tokens ──► WORKING GRAPH (mutable, per document, typed, bounded) ◄──── the cycle ────► READOUT ──► text
                     tokens · sentences · entities · quantities · collections      ADDRESS → READ → TRANSFORM → WRITE → (re-address | STOP)
                     events · goals · results · capability occurrences
```

[One graph, five decisions](principles.md#2-graph-native-requirements-2026-12-08)
governs how QLM addresses, extends, selects, commits and retains graph occurrences.
The execution cycle above describes how work is performed. The five decisions describe
what controls that work and what survives it.

Use [computational authority](computational-authority.md) as the consolidation
acceptance test. Rewire a dependency with the binary fixed and verify the
first changed computation, its consumers and replay.

The [completion register](completion.md) separates necessary operations,
independent execution routes and open findings for the 32 open obligations.

[Knotrail](knotrail.md) is the preferred graph infrastructure. Its
[ordered visitor](walk-rows.md) expands borrowed rows. Its indexes preserve outgoing
slots and independent incoming arrival order. Its structural primitives follow
directed chains, journal typed graph edits and [check cycles](knotrail.md#cycle-checks)
before a write plan commits. The [implementation inventory](graph-implementations.md)
tracks which structural responsibilities remain. QLM interprets their
meaning and controls admission. See the [retirement register](knotrail.md#retirement-register)
for the remaining boundaries and [execution history](execution-history.md)
for what future reads and edits must be able to reconstruct.

The [foundation scoreboard](foundation.md) says what must be finished before training resumes. A
[supplied program](program-read.md) can already decide words through `qlm run`.

Start with the [ten rules](../../AGENTS.md#architectural-constitution) and the
[guardian review](guardian.md) and [architectural reset](principles.md#del4-architectural-reset). For a concrete test, leave the words, values and parameters fixed
and change one directed edge. Trace which prediction or later computation changes, which witnesses
survive and which unrelated bindings stay intact.

Read the [native acquisition assessment](native-acquisition.md) and
[Python dependency register](python-debt.md) before changing training or execution.

## The elements

| element | document | responsibility |
|---|---|---|
| principles | [principles.md](principles.md) | **the rules that do not change**: identity, graph-native requirements, learning constraints, engineering and experimentation rules |
| representation | [representation.md](representation.md) | what something means: embeddings, roles, classes, value representations |
| state | [state.md](state.md) | what the model knows (model graph) and is thinking about (working graph): identity, typed values, relations, provenance, budgets, the lifecycle of a result |
| addressing | [addressing.md](addressing.md) | finding relevant information or computation: one contract, many scorers (lift, bilinear attention, exact, relations, capability proposal) |
| transformation | [transformation.md](transformation.md) | applying operations to what was read: supplied ALU, acquired capabilities, statistical transforms; writing results back |
| cycle | [cycle.md](cycle.md) | the ONE bounded cycle driver over acquired capabilities, effects and dense transforms: beam, budgets, regions, templates, goal tests and stopping; its declared searches |
| selection | [selection.md](selection.md) | the ONE selection contract every read's open test, mixture, commit and expiry goes through; per-family policy as declared data |
| capabilities | [capabilities.md](capabilities.md) | executable knowledge: acquisition, identity, verification, composition, merging, execution modes |
| effects | [effects.md](effects.md) | retired on 30 December 2026: what events that change state could do, where the code is, and the requirement for later research |
| readout | [readout.md](readout.md) | expressing the resulting state as language |
| learning | [learning.md](learning.md) | how each part is learned, and what is allowed |
| processes | [processes.md](processes.md) | pre-training, mid-training and inference as processes on the architecture |
| code | [code.md](code.md) | crates and their layering, where code goes, optional Python interfaces |
| status | [status.md](status.md) | what is implemented, transitional or still target; the migration and its gates |
| state audit | [state-audit.md](state-audit.md) | everything a model and a session keep, what is learned, derived or duplicated, and the choices that only the code makes |
| native text | [native-text.md](native-text.md) | a session's text held directly as a Knotrail graph: what was checked, what it costs, what is left, and the decision on slots, the numeric read and spelling |
| dependence on ordinary text | [dependence-on-text.md](dependence-on-text.md) | whether cutting a relation of the graph changes predictions on held-out stories |
| review | [review-2026-12-08.md](review-2026-12-08.md) | the independent post-convergence review: findings, fixes, remaining compromises and readiness |

Every mechanism in the engine or in an experiment must have a place in one of these elements. If it does not, it is
architectural drift: see [principles.md](principles.md) §5.

The evidence behind this design (what was tried, what worked and what failed) is the stocktake of 2026-12-08
([`docs/stocktake/`](../stocktake/README.md): the current and target architecture, the consolidation plan, the learning audit),
summarised in [status.md](status.md).
