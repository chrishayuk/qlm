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
Also ``trace_call`` (per-step execution records) and effects (``Effect``, ``acquire_effect``), described where they
are imported below. Python executes and acquires programs. It does not run the model's cycle: Rust applies
capabilities and effects to the working graph.

Every bound is the caller's; a failed or over-budget call raises ``ValueError``, never a guess.
"""
from ._engine import acquire, merge  # noqa: F401
from ._engine import Capability, Library, call_operation, capability_id  # noqa: F401

__all__ = [
    "acquire", "merge", "call_operation", "capability_id", "Library", "Capability",
]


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
# capabilities whose output is a change of working-graph state. Rust applies them.
# - ``Effect.from_terms(arity, updates | None, query | None, *, steps)``, ``Effect.from_json(doc)``, ``to_json()``,
#   ``id``, ``arity``, ``kind``, ``origin`` ("acquired" from ``acquire_effect``; "supplied" from ``from_terms`` or
#   ``from_json``, whatever the document says), ``evaluate(n, roles, *, result_bits, work_bits, store_bits, work)``;
# - ``acquire_effect(examples, *, ops, max_size, max_terms, max_orientations, steps, store_bits, result_bits,
#   work_bits, max_expansions, max_steps, time_limit_secs)``: the acquisition result, ``effect`` an ``Effect``.
from ._engine import Effect, EffectRefusal, acquire_effect  # noqa: E402,F401

__all__ += ["Effect", "EffectRefusal", "acquire_effect"]

# Promotion (R12; ``qlm_synth::compose``; docs/architecture/capabilities.md): acquire -> compose -> verify (functional)
# -> promote -> reuse. ``promote_template(template, constants, library, cases, *, domain, work, store_bits,
# result_bits, work_bits, max_steps)`` compiles an invoke-only template (the JSON
# form of ``qlm_program::template``; ``constants`` the constants' values) into ONE program calling the step capabilities by content
# id, executes it on the caller's ``cases`` ([{"inputs": [...], "output": v}]: fresh inputs, outputs from the caller's
# own reference; a FUNCTIONAL TEST, not a proof) and inserts it into ``library`` (a ``Library``) with provenance
# (mode "acquired", ``composed_from`` the step ids, ``template`` the template id, ``verification``). Returns {id, new,
# entry, provenance, steps}; an identical program is not duplicated (``new`` False). Effect or dense steps, bad
# references, unknown ids, arity mismatches and failing cases raise ValueError, the library unchanged.
# ``Library.entry(id)`` gives its entry; ``Library.provenance(id)`` the record.
from ._engine import promote_program, promote_template  # noqa: E402,F401

__all__ += ["promote_template", "promote_program"]

# Capability addressing (C1; ``qlm_block::capability_address``; docs/architecture/capabilities.md): which Capability
# node the next step calls is a read of the graph, scored by a counted table P(capability | state features) (class A).
# ``fit_capability_address(records, smoothing, *, families) -> CapabilityAddress`` counts the table from records
# ``[(features, capability_id)]`` (``to_json``, ``from_json``, ``content_id``, ``log_scores(features, candidate_ids)``).
# ``CAPABILITY_FEATURE_FAMILIES`` names every feature family (index-free and value-free),
# ``CAPABILITY_INPUT_FAMILIES`` those that read no partial derivation.
from ._engine import (CAPABILITY_FEATURE_FAMILIES, CAPABILITY_INPUT_FAMILIES, CapabilityAddress,  # noqa: E402,F401
                      fit_capability_address)

__all__ += ["CAPABILITY_FEATURE_FAMILIES", "CAPABILITY_INPUT_FAMILIES", "CapabilityAddress", "fit_capability_address"]
