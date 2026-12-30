"""A saved model with parts above its base: ``Model.engine`` runs the base alone, and ``qlm.load(path).session()`` runs
all of it. The model is the small one that the Rust CLI fits for the tests (native_fixture.fitted: an exact memory
composed onto its base). The library of programs, its promotion provenance and the address are checked in memory.

    python python/tests/test_composed_load.py
"""
import json, shutil, sys, tempfile

import numpy as np
import qlm
from native_fixture import fitted

FAILS = []
TEXT = "the dog ran to the"
# MID-CURRICULUM-001's acquired arithmetic.add, as promoted (r0 = r1 + r2)
ADD = {"frame": {"data": 4, "constants": [0, 1]}, "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
       "interface": {"inputs": [1, 2], "output": 0, "memory": "none", "steps": {"base": 6, "per_unit": 4, "max": 16384}}}


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def loader(tmp):
    """The two ways to run the fitted model, whose exact memory is composed onto its base."""
    m = qlm.load(fitted(tmp, "composed"))
    v = m.engine.v
    check(m.saved.stages == ["exact_memory"] and "exact_memory" in m.saved.parts, "qlm.load gives the model's parts")
    check(m.engine.id == m.id, "the base goes by the revision's name")
    s = m.session(200)
    s.push_text(TEXT)
    lp = np.asarray(s.next_log_probs())
    alone = m.engine.story_session(200)
    for t in m.encode(TEXT):
        alone.push_unscored(t)
    check(lp.shape == (v + 1,) and abs(float(np.logaddexp.reduce(lp))) < 1e-9,
          f"the session's next distribution covers the vocabulary and END ({v + 1} ids) and sums to 1")
    check(not np.array_equal(lp, np.asarray(alone.next_log_probs())), "the session runs the composition (not the base alone)")
    # token origins pass through prompt, scored and generated text and change no prediction (test_story_features.py
    # checks that the candidates carry them)
    text, more = "the dog ran to the park . she had a ball .", "the cat sat on the mat ."
    seen, other = m.session(200), m.session(200)
    for x, o in ((seen, "observed"), (other, "statistical")):
        x.push_text(text, o)
        x.push(m.END, o)
    check(seen.generate(8, stop_at_end=False) == other.generate(8, stop_at_end=False), "origins change no generation")
    for x, o in ((seen, "statistical"), (other, "observed")):
        x.push_text(more, o)
        x.push(m.END, o)
    check(np.array_equal(seen.next_log_probs(), other.next_log_probs()), "origins change no prediction")
    check(m.capabilities is None and m.capability_address is None,
          "a model without a library has none, and no capability address")


def capabilities():
    """The capability library, its promotion provenance and the capability address, in memory."""
    lib = qlm.capabilities.Library()
    add = lib.add(json.dumps(ADD))
    check(lib.call(add, [7, 12], 1000, result_bits=64, work_bits=128, store_bits=1 << 16)[0] == [19],
          "a capability in the library executes")
    check(lib.provenance(add) is None, "a capability added without provenance has none")
    succ = qlm.capabilities.promote_template(
        [{"kind": "invoke", "op": add, "operands": [{"input": 0}, {"constant": 0}]}], [1], lib,
        [{"inputs": [n], "output": n + 1} for n in range(8)], domain="integers 0..=7", work=1000,
        store_bits=1 << 12, result_bits=64, work_bits=128, max_steps=1 << 20)
    prov = lib.provenance(succ["id"])
    check(prov is not None and prov["constants"] and prov["composed_from"] == [add],
          "promotion records its provenance (with the constants hash)")
    table = qlm.capabilities.fit_capability_address([(["n:1"], succ["id"]), (["n:2"], add)], 0.5,
                                                    families=["inputs.count"])
    check(len(table.content_id) == 64, "the fitted capability address has a content id")


def main():
    tmp = tempfile.mkdtemp()
    try:
        loader(tmp)
        capabilities()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
