# ADDRESS-001 • Reference continuity between acquired capabilities

Owner requirement, 22 December 2026. Open acceptance contract. No change to
DB-67 parity, the [sealed protocol](protocol.md) or its [amendment](amendment-01.md).

**Computational equivalence must never imply referential equivalence.**

Any acquired capability must be able to return a reference through the shared
working graph. Another capability must be able to take that reference as an
operand, follow a relationship or request the payload when needed. Returning
a reference must not require reading its payload. An observation may already
have a stored value. Materialisation here means using that value in place of
the reference at a computational boundary.

## What must survive

* Preserve the source occurrence, directed relationship and role, scope, revision,
  provenance and ordered dependencies of each use. A word, value, position or
  graph-local node number alone cannot establish continuity.
* Permit prediction to pool evidence. Retain the alternatives, weights and
  support needed by future consumers. Where identity remains unresolved, keep
  alternatives distinct. An operation invariant across them may proceed once
  when equivalence is established. A distinguishing operation needs evidence.
* Validate each use independently. A pinned historical read must resolve its
  original version. A current use of superseded support must become ineligible.
  A new current read may then address the replacement. Never retarget history.
* Recover the same logical occurrence and dependency path from the frozen
  model and logged graph after cold reconstruction. No audit-only handle,
  external join, saved live pointer or repeated lexical search can substitute
  for the dependency actually used.

Use the common Address, weighted selection, qlm_program::exec and graph writes.
Address finds witnesses, Extend spends work, Select pools predictions, Commit
records justified resolution and Retain preserves future uses. Keep learned
knowledge in model data. No separate reader, relationship engine, deferred
executor or mandatory new Rust type follows from this contract.

## Open correction control

Add a symmetric second use to the owner's example. One acquired producer
addresses each observation. An ordinary acquired consumer subtracts the same
constant from each. Freeze the producer's choices before pooling. Check actual
operand origins and versions at the consumer in live and cold sessions.

| Independent branch | Tom's current apples minus 2 | Lily's current oranges minus 2 | Prior results as of the original observations |
|---|---:|---:|---|
| Both originally 3 | 1 | 1 | 1 and 1 |
| Correct only Tom to 5 | 3 | 1 | 1 and 1 |
| Correct only Lily to 5 | 1 | 3 | 1 and 1 |
| Sham or restored baseline | 1 | 1 | 1 and 1 |

Use a fresh clean fork per edit and verify the edited graph. Before any new
current read, check the old dependent use is ineligible for current computation
and still readable as history. Require the unrelated use, its dependency path
and its output to stay exact. Reconstruct each branch in a fresh process and
require deterministic replay, including full prediction bits for each matched
warm/cold pair. Verify that reference handoff precedes the consumer's payload
read. If the ordering is unobservable, report it as unverified.

Record operation identity, ordered operands, level, bounds, execution count,
reuse events and both dependency paths. [D2](../../architecture/deferred-commitment.md)
checks ordered operand identities for retained Result reuse. Distinct observations
of 3 alone do not meet that test. Include a positive reuse control with the same
eligible ordered operands and operation at the same level. Charge one execution
for proven equivalent work. Never force the two source identities to coincide
to obtain that saving. Report sharing and reference continuity separately.

This control complements the [crossed member test](address-001-open.md).
Numeric pins or correct arithmetic alone cannot establish general reference
handoff. Keep [D4 wake](d1-d2.md) separate by supplying all inputs here.
Exclude this illustration and its variants from acquisition and qualification.

## Delivery sequence

DB-67 parity and inspection → open ADDRESS-001 handoff → MATH-007 learned
operand selection → REL-009 independent composition → Native 2 integration.
D4 wake has its own path to Native 2. LARQL remains independent. Evidence for
a common learned mechanism requires transfer to both domains on unchanged
engine source. No such transfer is claimed here.
