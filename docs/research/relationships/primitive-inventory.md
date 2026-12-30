# ADDRESS-001 • Can acquisition produce a reference?

22 December 2026 · source audit at `42a37bc8` · [contract](reference-contract.md)
· [open controls](address-001-open.md)

**No ordinary route was found from a newly addressed graph occurrence to an
acquired capability's reference output.** Engine independently reached the same
conclusion and is tracking LI-11. The first missing observable is the producer's
choice of a member retained for later use. Downstream and cold scores are
unavailable. This finding concerns the audited acquisition and invocation paths.
It does not establish that the engine needs a new instruction.

## Four operations

| Requirement | Existing primitive | Boundary in ordinary execution |
|---|---|---|
| ADDRESS | [Address, Follow and Back](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-wgraph/src/address.rs) score graph-local nodes. WeightedPath can reach member Tokens. The [occurrence read](../../../crates/qlm-block/src/occurrence/mod.rs) learns bounded routes and records weighted witnesses. | A scored endpoint exists. The occurrence operator settles distance links. [SelectedRead](../../../crates/qlm-block/src/selected_read.rs) projects to word weights. Neither writes the chosen member as an acquired output on this path. |
| BIND | [Identity](../../../crates/qlm-block/src/cycle/identity.rs) represents weighted alternatives. [Numeric use pins](../../../crates/qlm-block/src/compose/numeric_step/frame_state.rs) preserve some resolved substitutions. | A weighted candidate can remain unresolved. A clause score establishes no unique member. No corresponding member use with pinned revision is written here. |
| DEREFERENCE | [Graph::node_ref and resolve](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-wgraph/src/state.rs#L467) convert between local node indices and handles. Graph attributes can then be read. [Store](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-store/src/lib.rs) accepts a node as a memory address. | Local bounds alone cannot authenticate document, revision, scope or provenance. A supplied memory cell is separate from a live graph read. No acquired consumer requests the selected member's content here. |
| COMPOSE | Graph addressing can start from a node. [Template references](../../../crates/qlm-program/src/template.rs#L76) name an input, constant, prior output or versioned state. | These identify program wiring. [InvokeTransform](../../../crates/qlm-block/src/cycle/invoke.rs#L180) pairs operand nodes with existing value attributes. No ordinary second acquired address starts from a first capability's chosen member. |

## Where could a new handle come from?

1. **Existing handle.** [Value::Ref](../../../crates/qlm-alu/src/value.rs)
   stores a node ID. [Eq](../../../crates/qlm-alu/src/alu.rs#L118) compares IDs.
   A supplied argument or literal can be carried through a program. Forwarding
   it tests transport only. [Graph constants](../../../crates/qlm-block/src/invoke/constant.rs)
   reject references. An integer equal to a node index is still an integer.
2. **Program execution.** [Steps](https://github.com/chrishayuk/qlm/blob/4e8b2ec7/crates/qlm-step/src/lib.rs#L65)
   can read, write, apply an ALU operation or halt. Calls compose these actions.
   No [ALU operation](../../../crates/qlm-alu/src/op.rs) constructs a live graph
   address. [caller_memory](../../../crates/qlm-program/src/exec.rs#L239) builds
   indexed cells. [Invocable](../../../crates/qlm-block/src/invoke/step.rs#L80)
   rejects operations requiring caller memory and passes no graph store. Allowing
   an argument through Domain::Any does not supply the missing address.
3. **Acquisition.** The [synthesis task](../../../crates/qlm-synth/src/task.rs#L148)
   uses integer inputs, memory and expected outputs. [Exact acceptance](../../../crates/qlm-synth/src/exact.rs)
   checks integer results. This cannot by itself teach a fresh graph reference.
   Separately, learned occurrence scoring can identify endpoints without making
   them executable outputs. Neither route demonstrates an acquired handoff.

## Discriminating evidence

On the open two-source panel, Engine (dd32f508) and Delivery (ebed71d2) each
report 16/16 endpoints, 8/8 correct source rankings, both forms admitted in
4/4 mixed cases and the shared form excluded in 4/4 equal cases. Delivery reports
bit-identical full log probabilities for cup/cup versus hat/hat within each query.
This is a text contrast. The missing write is established by inspecting the operator.
Both checkpoints used the same prompts, so the second run adds no independent
scenes. Gym confirmed custody of 5,974 exposed prompts at the time of this audit.
See the [historical controls](address-001-open.md#historical-negative-controls).

**First acceptance observation.** Show a trace from an ordinary acquired producer
on a fresh document through the scored member, justified selection and retained
use before any payload demand. Change allocation order, preserving relationships.
Require the same logical occurrence under correspondence. Then change membership
at fixed surface forms and require the trace to move. Reject literals, supplied
handles, externally selected winners and reconstructed lexical guesses. Only
then run the crossed consumer and cold controls. An existing graph relationship
would suffice if it meets the contract. Keep D4 wake independent.

## Verification

59 existing tests passed on the pinned tree. They check components, including
reference equality, graph state, region handling, memory and execution limits.
They do not exercise an acquired reference handoff. No model was fitted.

```sh
perl -e 'alarm 180; exec @ARGV' cargo test --locked --offline -j 2 \
  -p qlm-alu -p qlm-store -p qlm-step -p qlm-program -p qlm-wgraph \
  --test type_matrix --test store --test step --test window --test state --test region --test refusals
perl -e 'alarm 25; exec @ARGV' cargo test --locked --offline -j 2 -p qlm-alu --lib equality_by_kind
```
