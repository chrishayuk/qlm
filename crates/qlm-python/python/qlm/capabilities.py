"""Transformation: acquired capabilities executed exactly (``qlm-program`` and its canonical JSON form).

- ``call_operation(entry, args, work, ..., memory=None, window=None)``: execute a library entry (JSON text) on integer
  arguments (with a caller memory for an operation that reads memory);
- ``capability_id(entry)``: its content identity (SHA-256 of the canonical form; 64 hex digits);
- ``acquire(request) -> dict``: acquire a program from examples, in-process (a ``qlm-synth`` request as a dict,
  with its own budgets; the result as the binary prints it; the GIL released while it searches);
- ``merge(documents) -> dict``: merge libraries of acquired programs (as ``qlm-synth merge FILE...``);
- ``Library``: a content-addressed store (``add(entry) -> id``, ``call(id, args, work)``, ``ids()``); a checkpoint
  carries one as its ``capabilities/1`` section (``qlm.load(path).capabilities``, ``write_sections(..., capabilities=)``);
- ``Capability(entry, name=, domain=, work=, store_bits=)``: a capability offered to derivations
  (``qlm.transitional.derive(..., capabilities=[...])``), applied only inside its domain;
- ``Invocable``, ``CountedKeys``, ``BindTable``, ``operands``, ``state_features``, ``invoke_step``: the cycle over
  the working graph (address by counted keys, filter by arity/domain/definedness, bind, execute, write a Result node);
  ``invoke_step(..., bindings="with_repetition")`` lets one operand fill several slots (``multiply(x, x)``);
  ``write_constant(graph, value)`` writes a constant operand node (``add(x, 1)``), ``is_constant(graph, node)``;
  ``add_constant`` is its deprecated former name.
- ``derive_on_graph(graph, state, policy, **search)``: derives on a ``qlm.graph.Graph`` itself (records, the goal and
  every Result written there, each level reading the last; Result nodes carry provenance "supplied" or "acquired"
  with the capability's id; arguments as ``derive``), and
  ``answer_values(graph, goal)``: the answer distribution read back from the graph.

Also ``trace_call`` (per-step execution records), effects (``Effect``, ``observe``, ``current_state``, ``versions``,
``apply_effect``, ``acquire_effect``) and the bounded cycle over invoke, effect and dense steps (``run_cycle``,
``DenseMap``), described where they are imported below.

Every bound is the caller's; a failed or over-budget call raises ``ValueError``, never a guess.
"""
from ._engine import acquire, merge  # noqa: F401
from ._engine import Capability, Library, answer_values, call_operation, capability_id, derive_on_graph  # noqa: F401
from ._engine import BindTable, CountedKeys, Invocable, invoke_step, operands, state_features  # noqa: F401
from ._engine import is_constant, write_constant  # noqa: F401

__all__ = [
    "acquire", "merge", "call_operation", "capability_id", "Library", "Capability", "derive_on_graph", "answer_values",
    "Invocable", "CountedKeys", "BindTable", "operands", "state_features", "invoke_step", "write_constant", "is_constant",
]


def add_constant(graph, value):
    """Deprecated: the former name of ``write_constant`` (the engine's ``invoke::write_constant``)."""
    import warnings
    warnings.warn("qlm.capabilities.add_constant is deprecated; use write_constant", DeprecationWarning, stacklevel=2)
    return write_constant(graph, value)

# Labelled execution (qlm-program `modes`): ``EXECUTION_MODES`` (supplied, acquired, verified, unverified-native) and
# ``ModeExecutor(capabilities, callables, order, *, proofs, contract, result_bits, work_bits, store_bits)``: every
# call served by the allowed modes in order or refused, never silently native; ``report()`` counts calls by mode;
# ``step_allowance(contract, args)``: the steps a contract allows a call.
from ._engine import EXECUTION_MODES, ModeExecutor, step_allowance  # noqa: E402,F401

__all__ += ["EXECUTION_MODES", "ModeExecutor", "step_allowance"]

# Per-step execution records (requirement 9): ``trace_call(entry, args, work, *, result_bits, work_bits, store_bits,
# trace_bits, snapshots=0)`` and ``Library.trace(id, ...)``: the same execution as ``call_operation`` /
# ``Library.call`` with every machine step recorded (``index``, ``instr``, ``op``, ``reads``, ``writes``, ``error``)
# within ``trace_bits``; ``initial`` and ``final`` are the registers before the first and after the last step;
# ``status`` says "halted", "trace_full" or "failed". Registers between steps are opt-in: ``snapshots=k`` adds
# ``snapshots`` = [{after, registers}] after every k-th step (0, the default: none; replay ``writes`` from
# ``initial`` to rebuild any step). Memory bound: without snapshots the result is proportional to the records, so
# bounded by ``trace_bits``, plus two register files; each snapshot adds one register file. A nested call's inner
# steps are not recorded: one literal WRITE per result stands for the call.
# Memory (requirement 10): an operation that reads memory takes ``memory=[ints]`` (the cells at addresses 0..) and,
# to read through a window, ``window=(base, stride, len)`` (the cells base + stride*i, at address i), on
# ``trace_call``, ``Library.trace``, ``call_operation`` and ``Library.call`` alike; bounded by ``store_bits``; read,
# never written. Without one it raises ValueError (NoMemory). In a record's ``reads`` a memory site is ``"[i]"`` (the
# address the operation names: through a window, the window's index) and a register ``"r<i>"``; a READ lists its
# address register then the cell. Memory is read-only, so the result states it once (``memory``, ``window``), not in
# each snapshot.
from ._engine import trace_call  # noqa: E402,F401

__all__ += ["trace_call"]

# Effects (``qlm_program::effect``, ``qlm_block::effects``, ``qlm_synth::effect``; docs/architecture/effects.md):
# capabilities whose output is a change of working-graph state.
# - ``Effect.from_terms(arity, updates | None, query | None, *, steps)``, ``Effect.from_json(doc)``, ``to_json()``,
#   ``id``, ``arity``, ``kind``, ``origin`` ("acquired" from ``acquire_effect``; "supplied" from ``from_terms`` or
#   ``from_json``, whatever the document says), ``evaluate(n, roles, *, result_bits, work_bits, store_bits, work)``;
# - ``observe(graph, entity, value | None, *, mode, op, max_versions)``: a new state version (None: unknown);
# - ``current_state(graph, entity) -> EntityState`` (``kind`` "absent" / "unknown" / "value", ``value``);
# - ``versions(graph, entity)``: the entity's state nodes, oldest first;
# - ``apply_effect(graph, effect, bindings, n, *, mode, region_nodes, region_edges, max_versions, result_bits,
#   work_bits, store_bits, work)``: ``{"event", "states"}`` or ``{"result", "value"}``, or ``EffectRefusal``
#   (``kind``, ``role``, ``read``) with the graph unchanged; ``mode`` "supplied", or "acquired" for an effect whose
#   ``origin`` is "acquired" (ValueError otherwise);
# - ``acquire_effect(examples, *, ops, max_size, max_terms, max_orientations, steps, store_bits, result_bits,
#   work_bits, max_expansions, max_steps, time_limit_secs)``: the acquisition result, ``effect`` an ``Effect``.
from ._engine import (Effect, EffectRefusal, EntityState, acquire_effect, apply_effect, current_state,  # noqa: E402,F401
                      observe, versions)

__all__ += ["Effect", "EffectRefusal", "EntityState", "observe", "current_state", "versions", "apply_effect",
            "acquire_effect"]

# The bounded cycle (R11c; ``qlm_block::cycle``; docs/architecture/cycle.md): ONE cycle over invoke, effect and dense
# steps. ``run_cycle(graph, inputs, constants, *, goal_test, max_steps, beam, max_branches, max_rejected_nodes,
# max_expansions, max_work, kind_log_prior, region, goal=None, invoke=None, effect=None, dense=None, scope=None)``;
# every bound is required (per-kind lists are [invoke, effect, dense]). ``max_work`` charges proposing and applying.
# Status "reached" stops after the FIRST depth where any derivation was accepted (an oracle control must accept only
# at its target depth); "full": the graph refused to commit an accepted or continued step. A goal test that raises
# stops the cycle and re-raises. ``scope={"keep": n, "region": budgets}`` commits only the best n accepted chains. ``invoke`` = {caps, address, bind, top_caps,
# max_operands, max_bindings, bindings, result_bits, work_bits}; ``effect`` = {effects, score, top_effects,
# max_bindings, max_versions, store_bits, work, region, result_bits, work_bits}; ``dense`` = {maps, score, top_maps,
# max_operands}. A scorer is a callable(partial) -> log-scores, or per-depth score lists. ``goal_test`` is a
# callable(info) -> "accept" | "continue" | "reject" | (verdict, stop_log_prob), or {"kind", "carries"} (the type
# goal: a minimal baseline). At inference a goal test never reads a gold answer; a value oracle is an evaluation
# control only. ``DenseMap(name, from_type, to_type, matrix)``: a content-addressed dense map (``id``).
from ._engine import DenseMap, run_cycle  # noqa: E402,F401

__all__ += ["DenseMap", "run_cycle"]

# Promotion (R12; ``qlm_synth::compose``; docs/architecture/capabilities.md): acquire -> compose -> verify (functional)
# -> promote -> reuse. ``promote_template(template, constants, library, cases, *, domain, work, store_bits,
# result_bits, work_bits, max_steps)`` compiles an invoke-only template (exactly a ``run_cycle`` chain's
# ``template``; ``constants`` the cycle's constant values) into ONE program calling the step capabilities by content
# id, executes it on the caller's ``cases`` ([{"inputs": [...], "output": v}]: fresh inputs, outputs from the caller's
# own reference; a FUNCTIONAL TEST, not a proof) and inserts it into ``library`` (a ``Library``) with provenance
# (mode "acquired", ``composed_from`` the step ids, ``template`` the template id, ``verification``). Returns {id, new,
# entry, provenance, steps}; an identical program is not duplicated (``new`` False). Effect or dense steps, bad
# references, unknown ids, arity mismatches and failing cases raise ValueError, the library unchanged.
# ``Library.entry(id)`` gives an entry for ``Invocable``; ``Library.provenance(id)`` the record.
from ._engine import promote_program, promote_template  # noqa: E402,F401

__all__ += ["promote_template", "promote_program"]

# Capability addressing over the working graph (C1; ``qlm_block::capability_address``; docs/architecture/capabilities.md):
# which Capability node the next step calls is a read of the graph, scored by a counted table P(capability | state
# features) (class A), fitted from execution records.
# - ``write_capability_nodes(graph, library)``: one Capability node per library entry (as a composed session writes
#   them from ``capabilities/1``); ``capability_candidates(graph, library, *, domain, work, store_bits)``:
#   ``{"nodes", "caps" (Invocables), "not_callable" [(node, reason)]}``, a node the library does not hold refused;
# - ``capability_records(graph, chain, inputs, constants, *, families, goal=None)``: an Accepted ``run_cycle`` chain's
#   records ``[(features, capability_id)]``; ``capability_features(graph, inputs, constants, *, families, goal=None)``;
# - ``fit_capability_address(records, smoothing, *, families) -> CapabilityAddress`` (``to_json``, ``from_json``,
#   ``content_id``, ``log_scores(features, candidate_ids)``); ``run_cycle(..., invoke={..., "address": table})``
#   takes it as the invoke scorer. ``CAPABILITY_FEATURE_FAMILIES`` names every feature family (index-free and
#   value-free), ``CAPABILITY_INPUT_FAMILIES`` those that read no partial derivation.
from ._engine import (CAPABILITY_FEATURE_FAMILIES, CAPABILITY_INPUT_FAMILIES, CapabilityAddress,  # noqa: E402,F401
                      capability_candidates, capability_features, capability_records, fit_capability_address,
                      write_capability_nodes)

__all__ += ["CAPABILITY_FEATURE_FAMILIES", "CAPABILITY_INPUT_FAMILIES", "CapabilityAddress", "capability_candidates",
            "capability_features", "capability_records", "fit_capability_address", "write_capability_nodes"]
