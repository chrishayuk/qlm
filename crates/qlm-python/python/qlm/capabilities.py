"""Transformation: acquired capabilities executed exactly (``qlm-program``, ``qlm-synth``'s JSON form).

- ``call_operation(entry, args, work)``: execute a library entry (JSON text) on integer arguments;
- ``capability_id(entry)``: its content identity (SHA-256 of the canonical form; 64 hex digits);
- ``acquire(request) -> dict``: acquire a program from examples, in-process (a ``qlm-synth`` request as a dict,
  with its own budgets; the result as the binary prints it; the GIL released while it searches);
- ``merge(documents) -> dict``: merge libraries of acquired programs (as ``qlm-synth merge FILE...``);
- ``Library``: a content-addressed store (``add(entry) -> id``, ``call(id, args, work)``, ``ids()``);
- ``Capability(entry, name=, domain=, work=, store_bits=)``: a capability offered to derivations
  (``qlm.transitional.derive(..., capabilities=[...])``), applied only inside its domain;
- ``Invocable``, ``CountedKeys``, ``BindTable``, ``operands``, ``state_features``, ``invoke_step``: the cycle over
  the working graph (address by counted keys, filter by arity/domain/definedness, bind, execute, write a Result node).
- ``write_quantities(graph, state, derivations)``: records, the goal and the derivations as typed nodes of a
  ``qlm.graph.Graph`` (Result nodes carry provenance "supplied" or "acquired" with the capability's id), and
  ``answer_values(graph, goal)``: the answer distribution read back from the graph.

Every bound is the caller's; a failed or over-budget call raises ``ValueError``, never a guess.
"""
from ._engine import acquire, merge  # noqa: F401
from ._engine import Capability, Library, answer_values, call_operation, capability_id, write_quantities  # noqa: F401
from ._engine import BindTable, CountedKeys, Invocable, invoke_step, operands, state_features  # noqa: F401

__all__ = [
    "acquire", "merge", "call_operation", "capability_id", "Library", "Capability", "write_quantities", "answer_values",
    "Invocable", "CountedKeys", "BindTable", "operands", "state_features", "invoke_step",
]

# Labelled execution (qlm-program `modes`): ``EXECUTION_MODES`` (supplied, acquired, verified, unverified-native) and
# ``ModeExecutor(capabilities, callables, order, *, proofs, contract, result_bits, work_bits, store_bits)``: every
# call served by the allowed modes in order or refused, never silently native; ``report()`` counts calls by mode;
# ``step_allowance(contract, args)``: the steps a contract allows a call.
from ._engine import EXECUTION_MODES, ModeExecutor, step_allowance  # noqa: E402,F401

__all__ += ["EXECUTION_MODES", "ModeExecutor", "step_allowance"]
