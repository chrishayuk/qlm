"""Loading a checkpoint with composition sections: the base model loader refuses it (it would run the base alone and
ignore the composition), an explicit base-only load runs the base, and ``qlm.load(path).session()`` runs the
composition. Self-contained: the composed checkpoint is the small native model the Rust CLI fits for the test
(native_fixture.fitted: an exact memory composed onto its base), beside its base alone (the fit's base parts, read back
and written as a checkpoint of their own). A format 3 checkpoint holds no open vocabulary (spell) section and no Rust
route writes one, so spelling is covered by the Rust tests (crates/qlm-block/tests/spell.rs, compose.rs,
compose_atomic.rs), not here. A format 3 checkpoint holds language-only models: the native writer refuses the capability library (capabilities/1) as a section, with nothing written, and the library, its promotion provenance and the address
are checked in memory.

    python python/tests/test_composed_load.py
"""
import json, os, shutil, sys, tempfile

import numpy as np
import qlm
from native_fixture import CREATED, fitted, native

FAILS = []
TEXT = "the dog ran to the"
# MID-CURRICULUM-001's acquired arithmetic.add, as promoted (r0 = r1 + r2)
ADD = {"frame": {"data": 4, "constants": [0, 1]}, "nodes": [["ADD", 0, 1, 2, 4, 4, [1, 1, 1]]], "operations": [],
       "interface": {"inputs": [1, 2], "output": 0, "memory": "none", "steps": {"base": 6, "per_unit": 4, "max": 16384}}}


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def refused(f, want, what):
    try:
        f()
    except ValueError as e:
        check(all(w in str(e) for w in want), f"{what} ({e})")
        return
    check(False, f"{what} (not refused)")


def loader(tmp):
    """The loader contract on the fitted native model, an exact memory composed onto its base; its path."""
    out = fitted(tmp, "composed")
    base_path = os.path.join(tmp, "base")
    qlm.block.write_sections(base_path, CREATED, provenance={}, native=native(out))
    plain = qlm.load(base_path)
    v = plain.engine.v
    cid = json.load(open(os.path.join(out, "manifest.json")))["checkpoint_id"]

    # the base checkpoint loads as before
    base = qlm.block.BlockModel(base_path)
    check(base.id == plain.id, "the base checkpoint loads with qlm.block.BlockModel")

    # the base model loader refuses the composed checkpoint, naming what it would ignore and the ways to load it
    refused(lambda: qlm.block.BlockModel(out), ["composed checkpoint refused", "exact-memory/1", "mixture/1", "composition/1",
                                          "session()", "base_only=True"],
            "qlm.block.BlockModel refuses a composed checkpoint")

    # an explicit base-only load: the base model, its predictions exactly the base checkpoint's
    b = qlm.block.BlockModel(out, base_only=True)
    check(b.id == cid and b.v == v, "qlm.block.BlockModel(path, base_only=True) loads the composed checkpoint's base")

    # qlm.load: the model beside its sections; the session runs the composition
    m = qlm.load(out)
    check(m.id == cid and list(m.sections.composition) == ["exact_memory"], "qlm.load gives the model and its composition")
    check(m.predict(TEXT, top=5) == plain.predict(TEXT, top=5), "qlm.load's base predictions equal the base checkpoint's")
    s = m.session(200)
    s.push_text(TEXT)
    lp = np.asarray(s.next_log_probs())
    alone = plain.engine.story_session(200)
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
    check(plain.capabilities is None and m.capabilities is None and m.capability_address is None,
          "a checkpoint without a library has none, and no capability address")
    return out


def capabilities(tmp, model):
    """The capability library, its promotion provenance and the capability address, in memory; the native writer
    refuses the library as a section (format 3 holds language-only models until the read is wired), with nothing written."""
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
    w = {"writer": "python/tests/test_composed_load.py", "sources": []}
    bad = os.path.join(tmp, "with-library")
    refused(lambda: qlm.block.write_sections(bad, CREATED, native=native(model), capabilities=lib,
                                             provenance={"capabilities": w}),
            ["capabilities", "format 3 holds language-only models"], "the native writer refuses a capability library")
    check(not os.path.exists(bad), "no refusal wrote anything")


def main():
    tmp = tempfile.mkdtemp()
    try:
        capabilities(tmp, loader(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
