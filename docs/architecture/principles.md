# Principles

These are the rules that define QLM. They change only by an explicit decision of the project owner, recorded here with
its date. An experiment, a port or a refactor that conflicts with them is wrong, however well it scores.

**Owner decision, 18 December 2026.** The [architectural constitution](../../AGENTS.md#architectural-constitution)
summarises these rules. The [guardian review](guardian.md) applies them to production changes.
The test of graph authority is whether execution depends on editable relationships and preserves
the possibilities a later decision needs.

## Reference continuity between capabilities

**Owner decision, 22 December 2026.** These invariants refine constitutional rules 2, 4
and 8. They govern acquisition, execution and replay. They are requirements for the
architecture. Existing models need evidence of compliance before claiming composition.

* **Computational equivalence must never imply referential equivalence.** Share execution
  only when the work is demonstrably equivalent under the applicable contract. Preserve
  each use, its originating occurrence, direction, role, scope, revision, provenance and
  ordered dependencies. Superseded support loses current eligibility while remaining
  addressable as history. Validate each use independently and leave unrelated uses intact.
* **No reduction may destroy distinctions required by a subsequent computation.** A
  prediction may pool evidence while the shared graph retains the witnesses, alternatives
  and weights a later read needs. Keep distinct observations separate even when their
  values agree. Multiple paths to the same witness do not establish independent support.
* **Every capability must be able to produce references consumable by other capabilities
  through the shared graph.** A payload may already be stored. Producing and passing a
  reference must never require reading the payload or substituting it for the reference.
  A consumer can follow a relationship and request the payload only when needed. If the
  required identity remains unresolved, preserve the alternatives and the missing
  dependency. Work common to every alternative may proceed when equivalence is established.

To demonstrate composition, trace the operand an ordinary acquired consumer actually uses
from an independently acquired producer. Verify the handoff precedes any payload read
by that consumer. Change one relationship while keeping equal values fixed. Check the
affected dependency and an unrelated use, then restore and
reconstruct from the frozen model and graph record in a fresh process. The same logical
references and ordered dependencies must survive. A matching answer or a diagnostic
lookup alone cannot establish reuse.

Assess predictions, graph structure and execution independently. Check the answer,
the directed relationships and versions, and which operations ran when their own
dependencies became ready. Report missing effects even when prediction is bit-identical.

## Evidence and output eligibility

**24 December 2026.** Under rules 2, 4 and 8, **evidence eligibility and output
eligibility are independent properties**. Decide which occurrences inform a
computation and which outcomes can receive probability separately. A word with
zero output probability can still change a match length, the order of competing
forms or the relative odds of other words. Conversely, an eligible outcome does
not make each occurrence of that word a valid source.

Preserve the occurrence and its dependencies through the last computation that
uses them. Check the effect of withdrawing the evidence with the recipient set
fixed, then change the recipient set with the evidence fixed. Compare intermediate
reads, the full distribution and replay. Only discard information once all
remaining consumers are independent of it.

## DEL4 architectural reset

**Owner decision, 19 December 2026.** This supersedes conflicting compatibility and delivery
instructions. See the [owner ruling](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7857220583).
Correctness, architectural integrity and simplification take precedence over short-term scores.

- Use one authoritative working graph, one implementation per mechanism and shared contracts for
  execution, mutation and the five decisions. Re-establish capabilities through these contracts.
- Preserve Q-systems semantics. Share equivalent work while keeping distinct witnesses, roles,
  alternatives and their weights. Unresolved computations can wait. Aggregation for prediction
  must preserve every distinction needed later.
- Retention and current eligibility are separate. A historical result must still point to the
  source versions it used. Validate each witness before current use. Never silently substitute
  text, invent support or consume a stale dependency.
- DEL4 may break APIs and checkpoint formats, refit or retrain within §3. Preserve old code in
  Git and releases and preserve models with their frozen engines, settings, hashes and results.
  Incompatible inputs receive typed refusals. Optional migration is explicit and offline.
- Introduce no new architectural debt. Migrate callers and delete superseded mechanisms with
  each replacement. Existing transitional code is [inherited debt](status.md). Its presence
  grants no permission to build on it or preserve it for compatibility.

Every implementation PR answers **What did we unify? What did we remove? What architectural
debt did we eliminate?** Update the debt register alongside the lost-identity register.
Cite the affected callers, deletion diff and independent production test. Distinguish inherited
debt found during review from debt introduced by the change. Count a retirement only after
the deletion merges. Block duplicate paths, unjustified flags and abstractions without an
architectural purpose, even when scores improve.

## Rust-only model lifecycle

**Owner decision, 19 December 2026.** Python must be optional both to create QLM models and
to use them. From a prepared corpus, Rust owns vocabulary, tokenisation, estimation,
factorisation, optimisation, loss and gradients, readout and mixture fitting, memory,
graph mutation, all five decisions, program acquisition and composition, checkpoint
construction and validation, inference, generation, editing and evidence. Require a Rust CLI
demonstration on a machine without Python, including saving and reloading acquired programs.
Core crates must build and run without Python packages, embedding or subprocesses.

Python is limited to external orchestration, dataset curation and preparation, benchmarking,
reporting, thin bindings and isolated verification. References can compare outputs. They
cannot feed model construction, decisions, fitted parameters or semantic history. This
applies from the first experiment producing a model, including an unpromoted checkpoint.
A missing Rust mechanism is an engine requirement. Preserve historical experiments outside
the production path. Remove superseded implementations and migrate their callers together.

Language and graph authority are independent requirements. A Rust port still has to satisfy
the shared graph, execution, addressing, decisions and learning rules below. See the
[dependency register](python-debt.md) for outstanding work.

## Evidence integrity

**Owner decision, 19 December 2026.** Each of the five decisions must preserve what the
evidence establishes and what remains unknown. Use shared contracts to distinguish missing
support, pending identity, retired history and incomplete search. Count computations by
identity and preserve every operand position and distinct witness.

Commitment requires a recorded justification, scope, eligible dependencies, search
completeness and remaining uncertainty. A threshold applies only within a complete declared
scope. A sole survivor after pruning cannot establish uniqueness. See the
[guardian checks](guardian.md#evidence-integrity).

## 1. What QLM is

**Graph-native, neural-network-free, backpropagation-free (the target; see §3), with independently acquired and composable capabilities.**

*Status (2026-12-18, source 16be77c).* Composed distribution stages run through the
cycle. Some execution and writes still bypass its shared machinery. The story stores are
caches checked against Token nodes. Ordinary slot writes still identify entities by word,
overwrite relationships and require replay for earlier state. Controlled graphs can represent
namesakes. Admitting a program makes execution possible. It does not establish that the
model has learned when to select it. Live and historical inspection have coverage gaps.
See [status](status.md) and the [graph-native audit](graph-native-audit.md).

QLM asks whether an intelligent language model can be built without neural networks or backpropagation. It does not
imitate a transformer internally. It competes with a transformer's observable capabilities.

QLM is **a computational architecture that acquires language capabilities**, not a language model with computation
attached. Exact program acquisition, composition, merging and verification are among its strongest results. They are
part of the core architecture, not an extension.

The table states the target. Today the story, copy and block reads learn query/key projections over token nodes (an
attention-only function class), and parity between graph and array paths alone does not establish causal dependence on graph relationships. See
[`status.md`](status.md).

| | conventional transformer | graph-native QLM (target) |
|---|---|---|
| knowledge | distributed parameter weights | learned representations and relationships |
| attention | neural query/key/value projections | learned graph addressing |
| computation | neural layer transformations | acquired executable transformations |
| reasoning | successive neural activations | successive graph-state transformations |
| learning | end-to-end gradient descent | statistical learning and capability acquisition |
| growth | more training or adaptation | composable capability acquisition and merging |
| verification | behavioural evaluation | behavioural and structural verification (exact execution, proofs) |

## 2. Graph-native requirements (2026-12-08)

These are requirements; which of them the engine meets today is in [`status.md`](status.md) (see the status note in §1).

1. **Everything meaningful is addressable.** That includes tokens, entities, facts, relations, events, quantities,
   capabilities, goals and intermediate results.
2. **Attention is addressing.** It decides which information or computation is relevant to the current state.
3. **Capabilities are executable graph structures.** They are acquired, stored by content identity, addressed,
   composed and merged.
4. **Computation transforms state.** A result is **written to the working graph** where later operations can address
   it. Merely shifting output probabilities is not enough. This is the principle we lost sight of before the 2026-12-08
   stocktake.
5. **Learning changes the model graph; inference changes the working graph.** The model graph is immutable at
   inference. The working graph is per document and bounded.
6. **Generation expresses computational state.** The readout says what the state holds.
7. **Aggregation for prediction must preserve any identities, dependencies and alternatives
   required for subsequent computation.** Owner decision, 2026-12-18. Observing an output
   can update confidence without selecting a single explanation. A later read must be able
   to address the surviving witnesses. An audit record alone cannot do that. See the
   [graph-native audit](graph-native-audit.md) for migration gaps and acceptance tests.
8. **One graph, five decisions.** Owner decision, 2026-12-18. The working graph is the
   authoritative record of computational state. Learned parameters guide navigation over
   directed relationships. Execution writes new structure, provenance identifies the
   dependencies of a conclusion, and occurrences determine contextual lifetime. Prediction
   projects from this state. Indexes, caches and dense projections must be reconstructible
   from the graph and frozen model data.

| Decision | Question | Evidence to preserve |
|---|---|---|
| Address | What matters? | Eligible occurrences, directed roles, scope and visible versions |
| Extend | What is worth computing? | Which parent received work, its alternatives and the budget spent |
| Select | What should I predict? | Contributions of distinct actions to each observable outcome |
| Commit | What can I conclude? | The resolved occurrence, supporting dependencies and scope |
| Retain | What might matter later? | Live alternatives, their weights, dependencies and retirement reasons |

These decisions share the contracts below. They may recur in any order allowed by their
dependencies. An observation may change weights while several explanations remain open.
Closing an offer must leave independent live uses of a shared result intact. A consumed
intermediate can leave the active set once its required effects and provenance remain
available and any required recovery is safe within the declared budget.

**Acceptance test.** Hold immediate support and budgets fixed. Vary directed relationships
so an occurrence merits extension alone, retention alone, both or neither. Intervene on
each allocation independently and inspect downstream loss, actual dependencies, resource
cost and unrelated branches. A stopping probability alone does not establish the future
value of either allocation. Distinguish supplied graph controls from learned decisions.
Test transfer with the same frozen parameters on unfamiliar tasks. No task routing,
private prediction paths or replacement of graph identity with pooled features.

This is a design requirement. Existing numeric search and settlement still couple some
decisions, as described in the [graph-native audit](graph-native-audit.md).

**Graph-native does not mean "everything is a lift table".** Embeddings, attention kernels, statistical tables and
specialised execution kernels stay where they are efficient. What is required is common semantics: shared identity,
shared state, common contracts for addressing and transformation, and results written back.

**Unification does not mean uniformity (owner, 2026-12-17).** Different algorithms are legitimate. Statistical
prediction, relational reasoning, arithmetic, memory retrieval, graph search and acquired programs may each use the
algorithm that suits them. None of them may have its own executor, its own addressing, its own state or its own
selection or settlement. They take part in **one capability representation, one execution contract, one
authoritative graph, one working state and one selection framework**.

| unified (one, shared) | may legitimately differ |
|---|---|
| capability representation (identity, inputs, outputs, provenance, contract) | algorithm |
| execution contract | numerical kernel, inside the one execution contract |
| graph authority | addressing strategy, through `Address` |
| working state (no private stores) | scoring function, through the selection framework |
| selection framework | search strategy, as declared policy data |
| resource accounting | representation dimensions |
| settlement semantics | acquisition method, within §3 and §4 |
| provenance | |

A difference between mechanisms is declared as data through the shared contract (a policy, a scorer, a search order,
a kernel the contract runs). It is never a private path. None of the right-hand column licenses a family's own
executor, addressing route, state or selector. A mechanism that needs one is a missing piece of the shared contract:
extend the contract instead.

**The graph has to be richer than the original token graph.** The research showed that the graph pays when its nodes
are exact typed things (entities, quantities, results, capabilities) and its transformations execute. Re-addressing
written statistical features gained nothing (WG-001 to WG-003). The working graph therefore holds uncertain statistical
features *and* exact typed values side by side.

## 3. Learning constraints (2026-12-08, tightened the same day)

**The claim QLM is building towards: no neural networks, no backpropagation; statistical optimisation is allowed.**

| learning method | status |
|---|---|
| counting and probability estimation | allowed |
| factorisation (PPMI, SVD, NMF) | allowed |
| EM, Baum-Welch, Bayesian inference | allowed |
| local regression and convex optimisation of one component (log-linear readouts, penalised fits) | allowed |
| the local gradient of a single statistical objective with respect to that objective's own parameters | allowed |
| exact program synthesis, refinement, induction, composition, content-addressed merging | allowed |
| formal verification | allowed |
| **credit propagated backwards through another component**, even a single frozen one (the attention step, value tables, read and story-read credit through the frozen readout, the interaction block) | **transitional**: inherited debt, to be replaced by allowed methods (EM over addressing, counted relevance, closed-form fits). No new mechanism may introduce it |
| credit across two or more components; end-to-end backpropagation | not allowed |
| neural networks, MLPs/FFNs, learned affine and activation stacks, random-feature networks, learned projection stacks fitted jointly | not allowed |
| neural embeddings, transformer-derived features, distillation from neural language models | not allowed |

Neural models may exist only as labelled comparators and as external evaluation judges. They never feed training,
features or inference.

Matrix products, embeddings, softmax and SVD are mathematics, not neural networks. **Today QLM is not gradient-free
and not yet backpropagation-free**: the transitional cross-component credit remains. Say that until it is removed.

The audit of every learning procedure is
[`../stocktake/09-learning-audit.md`](../stocktake/09-learning-audit.md). The interaction block is the first case to
resolve: its credit can cross two components.

**Learned structures must be inspectable and mergeable on their own.** Every learned object (a table, an addressing
matrix, a capability, an effect) can be examined, attributed and, where it applies, merged by content identity.

## 4. Engineering principles

1. **Machinery in Rust, knowledge as data.** Acquired algorithms, tasks and learned summaries are data with recorded
   provenance. They are never compiled into Rust functions.
2. **Nothing task-specific in a crate.** Tasks, examples and expected answers belong to tests, fixtures and the
   research layer.
3. **One implementation per mechanism.** Optimisations preserve the same semantics and require parity tests. A migration that is
   meant to be equivalent is proven by parity within its declared scope. Historical research must remain reproducible
   through archived engine revisions and preserved model artefacts. The current engine is responsible for its current
   native model representation only. A model is historical once its engine revision has a verified archive tag
   (`archive/model/*`) and its artifacts are stored; B2Y is. Its implementation, file format and predictions impose no
   constraints on DEL4.
   Never introduce a compatibility path, duplicate state or fallback to match the benchmark.
   A semantic replacement may change predictions, refit parameters and evolve the checkpoint.
   Declare the intended difference before evaluation. Verify unaffected behaviour exactly
   against the PR base revision, including other reads, unaffected positions and sessions
   without the triggering structure. Require exact deterministic replay at each revision.
   Report regressions in quality and resource use. Migrate callers and delete the superseded
   implementation in the replacement PR.

   Fit DEL4 from observations of its own working graph. Graph addressing determines which
   occurrences and relationships enter semantic computation. Dense arrays may store attributes,
   score addressed candidates or buffer optimisation. Preserve the paths, versions and witnesses
   required by later decisions through aggregation. Rebuild caches from the graph and model.
   Native-0a is a statistical baseline. Native-0b requires evidence of relationship use under
   the [guardian criteria](guardian.md#b2y-and-del4).
4. **Determinism and bounds.** Every search, execution and write takes budgets supplied by the caller. Nothing has a
   default that hides a limit. A refusal is named; nothing is guessed.
5. **A crate is an architectural responsibility, not a technique.** Add modules before crates. The layering is in
   [code.md](code.md).
6. **Rust owns acquisition and execution.** Apply the [lifecycle rule](#rust-only-model-lifecycle)
   to every path that contributes to a model. The guardian reviews acquisition and inference together.
7. **Reproducibility.**
   - Evaluated candidates are frozen, by hashing their code, spec and artifacts, before they are scored.
   - Every score names its candidate's identity.
   - Corpora and evaluation sets have manifests.
   - Spent and sealed sets are recorded.
   - Nothing is tuned on test data.

## 5. Experimentation rules (preventing architectural drift)

Before 2026-12-08, experiments accumulated 9 private stores, 12 addressing mechanisms, 7 gate mechanisms, 6 executors
and 7 Python wrapper layers outside the architecture. To keep that from happening again, every new mechanism or
experiment must answer these questions before it is built:

1. **Which element does it belong to?** Representation, state, addressing, transformation, capability, readout or
   learning.
2. **Does it use the shared state?**
   - Contextual information lives in the working graph, as typed nodes, attributes and edges.
   - Results are written back.
   - No new private store, and no private copy of the token stream.
3. **Does it use the common contracts?**
   - Addressing is an `Address` implementation.
   - Execution goes through `qlm_program::exec`.
   - Mixing weights use the common weighted-selection contract.
   - No new gate family, executor or library format.
4. **Is its learning allowed** by §3? (No new cross-component credit.)
5. **Is it general?** No benchmark-specific rules, no routing by benchmark, no gold answers used at inference.

A mechanism that cannot answer these questions may still be explored as a **labelled spike**, but it is not merged
into a model, a candidate or the engine until it does. A spike cannot fit a model in Python or supply candidate parameters.

### Public API and computational authority

Both requirements apply to Research, Engine consumers, Pretraining, Midtraining,
Delivery, Workbench, benchmarks and model development tools. Record each result separately.

1. **Interface integrity.** Consumers use the supported QLM CLI, service, public bindings
   or `qlm-api`. Build Rust consumers outside the engine workspace. Every model-facing
   dependency path, including application libraries, must enter through the supported
   facade. An exported symbol in an internal crate does not establish a supported API.
2. **Computational authority.** QLM learns, saves and executes the complete predictive
   computation through the shared graph and declared state. A consumer that calls only
   public APIs and then learns mixture weights, reranks candidates or forms the final
   distribution externally fails this requirement. Evaluation may score sealed outputs.
   Its calculations cannot influence fitted state, selection or returned predictions.

- Knotrail supplies generic graph infrastructure. Only QLM uses it for model computation.
  QLM owns acquisition, addressing, evidence, selection, execution and persistence.
  The acquired model holds the learned relationships, weights, knowledge and declared state.
- Training supplies observations, supervision, curriculum and budgets. Research designs
  and evaluates experiments. Workbench interacts, inspects and visualises. Consumers may
  request declared interventions. They must never manipulate engine internals, directly
  edit checkpoint contents, call Knotrail for model work, duplicate a mechanism, fit or
  select predictions on the side, or keep independent authoritative state.
- If blocked, stop the dependent experiment. Record the missing capability, the closest
  existing contract and an acceptance test. Raise it with Engine. Engine extends shared
  machinery where possible, exposes and qualifies the supported API. Resume through that
  API. A gap cannot justify a consumer implementation.
- Label standalone mathematics, references, baselines and exploratory prototypes **external**.
  Keep them isolated from model state and decisions. They cannot earn native qualification.
  Engine implementation and internal contract tests may inspect internals. Only public
  consumer evidence qualifies a model.

The v0.4–v0.6 mixture, identity and TinyStories experiments are **external references**.
Their results and application-owned state cannot qualify a native model. Keep their
archives immutable and separate from model inputs. The [Engine requirements](engine-requirements.md)
define what has to be demonstrated before v0.7 can advance.

For every native claim, apply the [Guardian checks](guardian.md#computational-authority).
Demonstrating that a selected program runs establishes execution of that program. A claim
about learning its selector, distribution or stopping policy requires separate evidence
for that decision. Report supplied policy separately from acquired behaviour.

## 6. Public language

| claim | defensible? |
|---|---|
| No neural-network framework is required for QLM learning | yes |
| No conventional multilayer neural network | yes |
| No end-to-end backpropagation | yes |
| No backpropagation | **not yet**: credit through one frozen component remains (transitional, §3) |
| Learned capabilities are executable, verifiable and mergeable | yes, for the acquired capabilities (exact execution; 9 programs proved in Lean) |
| No gradients | **no** (convex statistical fits use gradients of their own objective) |
| No matrices or learned parameters | **no** |
| QLM cannot be written as a neural network | **do not claim** (many statistical models can be written in that notation) |
