# Implementation sequence and gates (for review, 2026-12-08)

This sequence follows the three windows you proposed. Each step is small, sits on the convergence branch
`engine/graph-native` (from origin/main), and must pass its gate before the next step starts. Every gate requires all of
the following to pass:
- `cargo test`;
- `cargo clippy --all-targets -- -D warnings`;
- `cargo fmt --check`;
- every Python parity test.

## Window 1: contracts (after this review)

| step | work | gate |
|---|---|---|
| 1.0 | Close the reference gaps in 05: archive the untracked artifacts, commit the cr1-em results, hash the research code in bench records | the R1–R4 hashes verify from the archive |
| 1.1 | C1: shared identity. `qlm-wgraph` depends on `qlm-alu`; `NodeId` unified; `Ref::{Node, Model}` | G1a: WG-001 Python parity unchanged; a `Value::Ref` round trip |
| 1.2 | C2: typed state. `add_node(kind)`, exact attributes with an index, edges with a reverse index, set and accumulate writes, node provenance | G1b: contract tests (error cases, budgets, limits); existing tests unchanged |
| 1.3 | C3: the `Address` trait with shared normalisation; Lift and Exact implementations | G1c: Lift scores bit-identical to `Graph::address` |
| 1.4 | C15: the CLI refuses composition features it cannot run (independent fix) | a test |

## Window 2: vertical slice (quantities, results and capabilities through the graph)

| step | work | gate |
|---|---|---|
| 2.1 | Quantity records written as Quantity nodes at push time (block depends on wgraph) | G2a: nr7-em-native numeric outputs identical |
| 2.2 | C7: `Derivation.op` → `{Alu, Capability(CapId)}`; derivations write Result nodes (value, derived_from, by, mode) | G2b: identical outputs; results addressable by Exact; a test that a later derivation reads an earlier Result node |
| 2.3 | C6: capability execution `(library, CapId)` + memory view through `qlm_program::exec`, with the curriculum001 library exported into the capability store (C8) | G2c: call parity with `exec::call`; the 42 capabilities checked on their declared domains |
| 2.4 | The Capability Address: a proposal from a learned key on the language state (INTEG-003's counted model as a first scorer), filtered by types, definedness and constraints, never by gold | G2d: INTEG-003 numbers reproduced through the engine (seen 86.0 / held-out 29.9) |

## Window 3: research gate and the first migration

| step | work | gate |
|---|---|---|
| 3.1 | **G3, the research gate (H1/H2).** Fresh, independently authored paraphrases, counterfactual problems and unfamiliar compositions, written before any scoring and frozen with hashes. Arms: the INTEG-003 lexical classifier; static semantic addressing; addressing from contextual graph state; addressing after executable transformations; graph writes disabled; shuffled representations. No gold at inference; refusals count as failures | **G3: graph-state arms beat the classifier and both controls outside their intervals. If not, stop here and report: further migration is not justified by H1** |
| 3.2 | If G3 passes: slots (entity nodes, relation edges, set writes, focus by recency), then collections (holds edges) | G3a: BIND-C and bAbI-where dev equal to cr1-em within ε; then the frozen candidate scored once |
| 3.3 | The weighted-selection contract (C4); remove the duplicates | identical outputs |

## Later (not authorised in this plan)

- Span copy and spell memory onto token and sentence nodes.
- Event and Goal nodes (H3, coherence).
- Learned scheduling and stop (H5).
- The text layer in Rust (C12), the API split (C13), the trace envelope (C11).
- Persistence: lift tables and capabilities as sections (C10).
- Resuming TinyStories and maths experiments from the converged architecture.

## Rules during convergence

- No new private stores, gate families or Python wrapper layers.
- No benchmark optimisation.
- R1–R4 stay frozen.
- Changes that are meant to be equivalent are proven by parity.
- Changes that are not equivalent are measured on dev and scored once on a frozen candidate.
- #64 and #66 may merge as transitional (your decision). `engine/integ-call` is rebased into step 2.3 rather than
  opened as a separate PR.
