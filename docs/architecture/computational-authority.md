# Computational authority

**The graph describes what is computed. The engine determines how to execute it.**

Use this as an acceptance test for [consolidation](remediation-322.md).
A row written to a graph proves storage. A changed answer after editing that
row proves a dependency. Neither demonstrates that the graph chose the next
operation. Test those claims separately.

Use the [MIGRATE-026 control](completion.md#addressing-expressiveness) to check
whether an address can reach a preserved distinction. Track the origin of the
next query, eligible occurrence roles and the declared continuation.

## How to challenge a claim

Freeze the binary, inputs, budgets and learned coefficients. Name the producer,
consumer, operand role, scope, revision, witnesses and expected first difference
*before* editing. Use the same admission, prediction and logging interfaces as
an ordinary session.

1. Reorder two noncommuting operations by changing dependencies. Predict each
   result independently. Renumbering or permuting storage with the same edges
   must preserve results. An ordered list is itself a declaration of order.
   Changing that list alone does not prove dependency scheduling.
2. Remove a necessary edge. Observe refusal, pending work with a recorded
   dependency, or the loss of that path. Report surviving predictions and
   trace any independent path that explains them. A fallback that reconstructs
   the missing computation from tokens fails this test.
3. Substitute one intermediate and check both the first affected consumer
   and an unrelated consumer. Repeat with equal payloads at different
   occurrences. Count one shared computation, its distinct consumers and the
   surviving provenance. Distinguish shared parameters from shared results.
4. Reject unknown schedules, ambiguous bindings and unsupported combinations
   before persistence. Test the importer as well as the reader. Refused writes
   must leave no partial checkpoint.
5. Restore the edge, replay from the log and reconstruct cold. Compare complete
   distributions, intermediate effects, trace, identity and charged work.
   Require exact equality for unchanged behaviour. Track unresolved branches,
   retention and limits separately from prediction.
6. Delete the former decision or traversal and name the test that would fail
   if it returned. Moving the same code behind a graph label earns no credit.

## Native audit

Scope is the public composition vocabulary, both checkpoint distribution steps,
the base language path, program invocation, learning and their execution
lifecycle. Paths below are relative to `crates/qlm-block/src` unless specified.
This is a source audit with specific intervention tests. Open rows are not
qualified by the passing tests of another row.

| Path | What supplies the computation today | Remaining test or deletion |
|---|---|---|
| Base story, block reads, routing, memory, heads, readout and correction | `model/execute.rs::position_from` reads token and model rows. Rust chooses first pass, contextual reads, head accumulation, transform and decode. Array access can preserve outputs. | Remove a required producer and trace whether an array or first-pass cache can reproduce it. Express the read dependencies before retiring mirrored execution. |
| Exact memory and mask terms | `compose/mod.rs::order` respects configured stage order. Rust builds the stack and selects the log or mass kernel and mask semantics. | The order test distinguishes reversed stages. A topology change independent of list position remains open. |
| Slots, identity and versions | `compose/slot_step.rs` reads scoped support and writes graph versions. `slots/deferred.rs` records bindings. Rule order and resumption still depend on the operator. | Repoint an equal-valued referent, inspect holder identity and run two successive deferred consumers under a shared-target budget. |
| Spelling | `compose/spell_step.rs` reads the open goal, prefix and remembered occurrences. `compose/session/push.rs` and `spell.rs` choose open, continue, close and settle. | Remove the prefix or remembered-form relation and trace the continuation. Frozen rows and atomic close are necessary. They cannot establish graph choice of the phase. |
| Numeric, boolean and continuation | `compose/numeric_step/offer.rs` and `boolean.rs` choose offers and gates. `quantity/derive_cycle.rs` binds model operations and acquired programs on the common cycle. The question frame, value expression and placement above spelling are specialised. | Separate a changed number binding from a changed operation dependency. Drop one operation, substitute a held result, then check the competing derivations and next word. |
| Occurrence, span copy and reuse | `occurrence/` consumes graph spans. Positive-depth missing spans refuse. Preparation and branch weights still have their own rules. | Compare preparation, corruption repair and removal without a repair. Verify which distributions survive and preserve different referents with equal words. |
| Clauses and selected reads | `compose/sections.rs` constructs the incoming row from the preceding read. `clause_read/` writes links and `selected_read/` consumes them. The named families and adjacency are built in. | Delete or repoint a clause link. Trace branch mass and later selected contribution separately before pooling. |
| Evidence and gated copy | `sections/steps.rs` binds position inputs. `compose/steps.rs` validates earlier producers, shares retained payloads and supplies aliases to a chain. Operator-specific scoring and settlement remain. | Challenge alias collisions, absent declarations and source substitution. An arbitrary Rust operator can still inspect a shared graph. Named-input checks do not sandbox such operators. |
| Capability address, invocation, effects and answers | `capability_address/`, `invoke/` and `cycle/invoke.rs` choose and bind candidates. Program IDs resolve to executable graphs. Enumeration, answer expression and when to offer a call are separate policies. | Remove a call target and a binding separately. Require typed refusal or a surviving identified alternative. Test an unseen graph with no new Rust branch. |
| Program control | `qlm-program/src/exec/control.rs` follows successor cells after each action. Exact execution and `qlm-synth/src/eval.rs` share the traversal for complete programs. | Preserve the trace and failure boundary under reordered, missing, tied and shared operands. The integer evaluator can conservatively refuse overflow. Exact validation remains mandatory. |
| Acquisition and fitting | `qlm-synth/src/{run,partial,enumerate,exact}.rs` distinguish incomplete programs, bottom-up terms and exact acceptance. `fit/plan.rs` and the family-specific fits prescribe estimation order. | Sharing complete control flow leaves partial search, term evaluation, hypothesis generation and fit plans separate. Show that a newly acquired composition runs through ordinary inference after reload. |
| Composition, edits and replay | `compose/build.rs`, `session/reads.rs` and `reconstruct/replay.rs` rebuild configured phases and replay transitions. Temporary rows expire with the position. | Move implicit phase dependencies into the representation. Compare logged edits, undo and cold reconstruction with all derived storage discarded. |

## Which order belongs to Rust?

Address, Extend, Select, Commit and Retain are responsibilities. They do not
define a mandatory five-step schedule. A read needs its inputs, an effect needs
validation before commit, and a live reference needs its target. Rust enforces
those constraints, caller limits, deterministic tie resolution and atomicity.
Whether to score before or after execution, retain an unselected alternative,
defer work or invoke another operation changes the computation.

`cycle/driver.rs::run_cycle` orders transform kinds, applies beam cuts,
scores proposals or executed candidates, commits regions and stops on the
first accepting depth. The search configuration controls some of these
choices. Challenge any remaining fixed choice with two feasible plans where
it changes a later reachable result. Moving it into another Rust dispatcher
would leave the same debt.

## Comparator controls

UNIVERSE-002 (isolated df773bc1) lost reversed and tied schedules during
import. Each should have changed 224 of 448 choices. Neither changed any.
A common offset also exposed finite padding as invalid support. Check exact
support under shifts, including sampling. Recentring alone cannot exclude
impossible outcomes. Zeroing the 154 eq1 coefficients left all 448 rows
unchanged. Check every consumer before deleting a dependency.

The isolated UNIVERSE-006 follow-up (43d6b46e) reports dependency-driven
dense ordering across shuffled IDs, tied and distinct blocks and held-out
configurations. Its separate plan path, empty composition, duplicate candidate
walk, dummy state, eager rows, incomplete provenance and failed-import residue
remain concerns. Neither comparator contributes a production retirement.
Keep GPT-2 integration and acquisition paused.

The UNIVERSE-007 handoff reports 173 changed choices in 448 trials when
swapping learned payload edges with identical arrays. Treat that as external
evidence. Reproducing a graph also requires pinning the source of derived
constants, operand precision, reduction grouping and projection shape.
Even equivalent real-valued expressions can change floating-point logits.
Require equality at the first affected row as well as the final choice.

## Executable controls

* `qlm-program/tests/exec.rs` changes successor cells with fixed instructions,
  tests shuffled node storage, missing control, exact replay and two consumers
  of one result. The 448 integer cases are a native analogue with an analytical
  oracle. They do not reproduce the comparator or test language accuracy.
* `qlm-block/tests/compose.rs` reverses declared stages and restores them.
  `tests/compose_sections.rs` and `tests/cases/compose_copy.rs` check import
  loss, malformed top stages and named copy dependencies.
* `qlm-synth/tests/call_parity.rs` compares search calls to exact execution.
  Preserve the independent arithmetic and trace oracles when changing both.
* Run the workspace and [release controls](../../tests/release/README.md)
  at the exact candidate revision. A previous release or a sibling branch
  cannot qualify a new head.

Engine owns the open rows until the indicated interventions and deletion
checks pass on the ordinary paths. Independent review precedes a count change.

## Frozen learned programs

The repository's MID-CURRICULUM-001 export contains 42 named capabilities.
The intervention in `qlm-synth/tests/library_import.rs` starts from those
existing learned programs. No model acquisition or promotion is needed.

In the acquired maximum operation the less-than edge goes to an increment
loop. Replacing only that edge with halt makes the output the left argument.
The edited operation is assigned its own content ID in a disposable library
and round-tripped through the operation format. On all pairs in 0 through 15
the analytical oracle predicts 120 changed and 136 unchanged results.
Removing the edge must give `NoRule` on exactly the 120. The original ID
must still produce the maximum with its original work. Both the conservative
integer evaluator and the exact engine are checked.

For every exported name the removal panel drops each populated top-level
control cell independently. The reference on e65c4d5d has 161 such cells
across names and 1,639 successful calls out of 1,680 attempts. The 41 refused
baselines supply no deletion evidence. Of 6,231 interventions on successful
calls, 3,089 return `NoRule` at the edited node and 3,142 preserve the
answer and work. Each successful baseline has at least one necessary edge.
The test pins the reference digest for identities, inputs by seed, success,
values and work. This panel does not exhaust possible inputs, recursively
edit every nested call or establish language-model use of these programs.

The native composition test changes 19 of 23 predictions by reversing two
stages. In the copy test the source is redirected from the slot output to
the base. The source changes at all 18 positions. Predictions and running
evidence change at 15 positions each. Three predictions survive the edit.
Both tests require repeatability after the edit and restoration.

## Spelling prefix intervention

The open spelling path is derived from committed input during session replay.
A Rust caller can also run the public spelling operator on a working graph.
These are different surfaces. The composed session has no logged edit for
`spell.next`. Do not expose an unlogged graph mutation to supply one.

With the word "ba" remembered, start the next word with "ab". Redirect
the Goal's first successor to the second symbol. The visible prefix is now
"b". In the fixed table in
`spelling_successor_edit_recomputes_mass_and_rejects_cycles`, its likelihood
is 1/3. Using the former "ab" likelihood of 1/21 would change the next
probability of "a" from 11/14 to 74/77. Compare every output bit with
the one-character construction, then undo the edit and compare with the
original. Removing the first edge gives an empty prefix. Settlement must
refuse it. A cycle must refuse without adding a character.

The operator now derives the likelihood along the current edges in order.
A temporary `spell.symbol` row holds one symbol. Reconstruct the open region
from input when migrating. The frozen table, vocabulary and model parameters
have the same meaning. Rust callers of `SpellStep::prefix` and
`SpellStep::text` must propagate the new error result. A missing symbol,
invalid ID, fork or cycle cannot supply a partial word.

This deletes a stored running probability and a second walk to find the tail
on append. It increases work on reads. For a length below the cap each
read evaluates the start conditional, then the observed symbol at each
later position using the same Witten–Bell calculation. The bound includes
these extra multiply-adds. Scoring every prefix of a long word has quadratic
cost in the number of symbols for a fixed order and alphabet. Engine owns
the cost and edit limitations. Any future reuse must preserve the edit and
cold reconstruction controls, including equal symbols on different paths.
Rust still initiates and closes a spelling. The intervention demonstrates
dependence of one distribution on its path, with no scheduling credit.

### Numeric reads follow occurrence order

A numeric operator can be shared across graphs whose node numbers and
local Token revision counters coincide. Those counters cannot identify
a document. Do not retain decoded words in the operator. Each read
takes its occurrences from the directed Token sequence. The same
projection supplies surfaces, question and sign context, lexical and
class keys, mention anchors, saying endpoints and the settlement's
previous Token. A closed spelling has to supply a complete, integral
symbol row of the stated width. An invalid chain or row is an error.

In `address_gate::successor_order_controls_both_numeric_addresses` the
same question mark follows two alternative operand orders. Change only
the successor relationships before its first read. The word and class
keys must each give the weight of a fresh document in the edited order.
Restore the edges, reverse storage order relative to reading order,
and cut the chain. Compare the whole word sequence and the persisted
key where present. These are supplied fault-injection controls. A raw
relationship edit does not re-execute already settled offers. Ordinary
edits still require the composed transition and reconstruction contract.

`NumericStep::words` and `ComposedSession::words` now return
`Result<Vec<String>, String>`. Remove calls to `words_rebuilt` and
share the immutable step instead of calling `fresh`. Rust callers of
`SpellStep::token_word` must propagate the outer Result. A successful
Python read still returns a list. Checkpoints are unchanged. Reading
all Token surfaces afresh costs linear temporary space in the number
of Tokens and decoded symbols. Repeated prefix reads can be quadratic.
There is no policy retirement or evidence of learned ordering here.
