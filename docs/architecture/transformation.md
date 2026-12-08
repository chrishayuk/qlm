# Transformation

A transformation applies an operation to what addressing read, and **writes its result back** to the working graph
([state.md](state.md), "The lifecycle of a result").

## Kinds

| kind | what | where | exact? |
|---|---|---|---|
| supplied ALU operation | arithmetic, comparison, logic on exact values; refuses rather than guesses | `qlm_alu` | yes |
| acquired capability | a program graph learned from examples, called by content id | `qlm_program::exec`, [capabilities.md](capabilities.md) | yes |
| statistical transform | learned value transforms (H2x), explicit interactions of named quantities | `qlm_block` (`transform`, `interact`) | no (weights) |

## Derivations: the implemented path (`qlm_block::quantity`)

- `Transform::{Alu(AluOp), Capability { id, name }}` is one step of a derivation.
- `DeriveConfig { ops, capabilities, depth, beam, max_abs, bound_from }` states every bound.
  - Capabilities (`invoke::Invocable`, binary) are offered after the ALU operations.
  - Each states its declared `Domain`, its work bound and its store bound.
  - Outside its domain, an application is refused.
  - A failed or over-budget execution gives no derivation.
- Derivations are scored by a learned `DerivationPolicy` (log-linear). The engine never scores by itself.
- `quantity::graph::write_derivations` writes every derivation as a Result node with provenance. A depth-2 derivation's
  `derived_from` edge points at the depth-1 Result node it consumed.

## Capabilities over the graph (`qlm_block::invoke`)

One step of the cycle:
1. **Address:** a log-score per capability, from any scorer.
2. **Filter:** arity against the operands, declared domain, and definedness (the program executes within its work
   bound).
3. **Bind:** counted `BindTable`, P(slot | operand features), over Quantity and Result nodes.
4. **Execute:** exactly, through `qlm_program::exec`.
5. **Write:** a Result node per candidate (`derived_from` in slot order; provenance Acquired with the content id),
   linked from the goal by probability.

A later step can require the previous result, so it re-addresses through the graph. `write = false` is the
writes-disabled control.

## Rules

- Every result that later steps or the readout use is **written**. Nothing is recomputed from re-parsed text.
- Exact transformations never approximate. Statistical transforms carry weights, not rounded values.
- A capability is applied only within its declared domain. Its acquisition domain is part of its contract.
