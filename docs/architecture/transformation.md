# Transformation

A transformation applies an operation to what addressing read, and **writes its result back** to the working graph
([state.md](state.md), "The lifecycle of a result").

## Kinds

| kind | what | where | exact? |
|---|---|---|---|
| supplied ALU operation | arithmetic, comparison, logic on exact values; refuses rather than guesses | `qlm_alu` | yes |
| acquired capability | a program graph learned from examples, called by content id | `qlm_program::exec`, [capabilities.md](capabilities.md) | yes |
| statistical transform | learned value transforms (H2x), explicit interactions of named quantities; supplied dense maps between dense types | `qlm_block` (`memory`, the block's transform stage; `heads`; `interact`; `cycle::DenseTransform`) | no (weights) |

## Derivations: the implemented path (`qlm_block::quantity`)

- `Transform::{Alu(AluOp), Capability { id, name }}` is one step of a derivation.
- `DeriveConfig { ops, capabilities, depth, beam, max_abs, bound_from }` states every bound.
  - Capabilities (`invoke::Invocable`, binary) are offered after the ALU operations.
  - Each states its declared `Domain`, its work bound and its store bound.
  - Outside its domain, an application is refused.
  - A failed or over-budget execution gives no derivation.
- Derivations are scored by a learned `DerivationPolicy` (log-linear). The engine never scores by itself.
- `quantity::graph::derive_on_graph` writes every derivation as a Result node with provenance as it is derived. A depth-2 derivation's
  `derived_from` edge points at the depth-1 Result node it consumed.

## Capabilities over the graph (`qlm_block::invoke`)

One step of the cycle:
1. **Address:** a log-score per capability, from any scorer.
2. **Filter:** arity against the operands, declared domain, and definedness (the program executes within its work
   bound).
3. **Bind:** counted `BindTable`, P(slot | operand features), over Quantity nodes, caller-declared constants and
   Result nodes. `InvokeConfig.bindings` says how slots are filled: `Distinct` (k-permutations of distinct operands)
   or `WithRepetition` (every k-tuple, so `square = multiply(x, x)`). Both enumerate in lexicographic order of operand
   indices (the distinct tuples keep their relative order under repetition), and both are bounded by `max_bindings`
   per capability: enumeration past it is refused, never truncated. Ties in probability keep this order.
4. **Execute:** exactly, through `qlm_program::exec`.
5. **Write:** a Result node per candidate (`derived_from` in slot order; provenance Acquired with the content id),
   linked from the goal by probability.

A later step can require the previous result, so it re-addresses through the graph. `write = false` is the
writes-disabled control.

**Under the cycle.** `invoke_step` is now one transform kind of the bounded cycle ([cycle.md](cycle.md)):
`cycle::InvokeTransform` runs, under its COUNTED binding, the same enumeration (`invoke::enumerate`, shared with
`invoke_step`, which stays as a thin wrapper with unchanged behaviour); its EXHAUSTIVE binding (the numeric read's
derivations) binds every capability over every ordered pair of distinct operands ([cycle.md](cycle.md#searches)), beside `cycle::EffectTransform` (effects) and `cycle::DenseTransform` (a
content-addressed matrix map between dense types, written as a new node). The driver owns the beam, budgets, regions,
templates and goal tests; multi-step derivations are run by it rather than by callers chaining `invoke_step`.

**Constants** (`invoke::write_constant`) are operands the caller declares as data: a Quantity node with an exact value,
the attribute `constant = true` and provenance Supplied (op `constant`). `operands` lists them after the quantities and
before the results, with features `kind:constant` and `constant:<value>`; they take no `rank`, and `state_features`
does not count them, so declaring a constant leaves the problem's features unchanged. A Result computed from one
names it in `derived_from` (`successor = add(x, 1)`). The engine declares no constant itself.

## Rules

- Every result that later steps or the readout use is **written**. Nothing is recomputed from re-parsed text.
- Exact transformations never approximate. Statistical transforms carry weights, not rounded values.
- A capability is applied only within its declared domain. Its acquisition domain is part of its contract.
