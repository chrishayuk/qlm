"""Loading a checkpoint with composition sections: the base model loader refuses it (it would run the base alone and
ignore the composition), an explicit base-only load runs the base, and ``qlm.load(path).session()`` runs the
composition. The composed checkpoint is written here: the published checkpoint ``bc`` (downloaded and verified into
$QLM_HOME) with an open vocabulary (spell section) composed onto it; and a checkpoint carrying a capability library
(section capabilities/1, with promotion provenance) and a capability address (section capability-address/1), exposed
by ``qlm.load(path).capabilities`` and ``qlm.load(path).capability_address``. Self-contained: no research data.

    QLM_HOME=$(mktemp -d) python python/tests/test_composed_load.py
"""
import json, os, shutil, sys, tempfile

import numpy as np
import qlm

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


def main():
    bc = qlm.load("bc")
    v = bc.engine.v
    # Include every letter in the fixture, including non-ASCII vocabulary.
    words = [w for w in bc.vocab if w.isalpha()]
    alphabet = "abcdefghijklmnopqrstuvwxyz?"
    alphabet += "".join(sorted(set("".join(words)) - set(alphabet)))
    voc = qlm.SpellVocab(v + 1, bc.index["<unk>"], alphabet, alphabet.index("?"))
    ng = qlm.CharNgram.count(words, 3, voc)
    spell = qlm.SpellSession(voc, ng, lam=0.5, half=2.0, beta=1.0, max_len=12, max_tokens=0)
    tmp = tempfile.mkdtemp()
    try:
        out = os.path.join(tmp, "composed")
        prov = {n: {"writer": "python/tests/test_composed_load.py", "sources": []} for n in ("spell", "composition")}
        cid = qlm.write_sections(bc.path, out, "test", provenance=prov, composition=["spell"], spell=spell,
                                 spell_text="sentences/1")

        # the base checkpoint loads as before
        base = qlm.BlockModel(bc.path)
        check(base.id == bc.id, "the base checkpoint loads with qlm.BlockModel")

        # the base model loader refuses the composed checkpoint, naming what it would ignore and the ways to load it
        refused(lambda: qlm.BlockModel(out), ["composed checkpoint refused", "spell/1", "composition/1",
                                              "session()", "base_only=True"],
                "qlm.BlockModel refuses a composed checkpoint")

        # an explicit base-only load: the base model, its predictions exactly the base checkpoint's
        b = qlm.BlockModel(out, base_only=True)
        check(b.id == cid and b.v == v, "qlm.BlockModel(path, base_only=True) loads the composed checkpoint's base")

        # qlm.load: the model beside its sections; the session runs the composition (the extended vocabulary)
        m = qlm.load(out)
        check(m.id == cid and list(m.sections.composition) == ["spell"], "qlm.load gives the model and its composition")
        check(m.predict(TEXT, top=5) == bc.predict(TEXT, top=5), "qlm.load's base predictions equal the base checkpoint's")
        s = m.session(200)
        ids = s.push_text(TEXT + " zorblat")
        check(voc.spell_id in ids, "the session spells an out-of-vocabulary word (the spell stage runs)")
        lp = np.asarray(s.next_log_probs())
        check(lp.shape == (voc.n_vocab,) and abs(float(np.logaddexp.reduce(lp))) < 1e-9,
              f"the session's next distribution covers the extended vocabulary ({voc.n_vocab} ids) and sums to 1")
        # an admission policy passes through prompt, scored and generated text (this base model has no story reader, so
        # no policy changes its predictions; test_story_features.py and the Rust tests check the effect)
        text, more = "the dog ran to the park . she had a ball .", "the cat sat on the mat ."
        every = {"observed": "all", "statistical": "all"}
        free, full, given = m.session(200), m.session(200, admission={"story_read": every, "memory": every}), \
            m.session(200, admission={"story_read": {"observed": "all"}, "memory": {"observed": "all"}})
        for x in (free, full, given):
            x.push_text(text)
            x.push(m.END, "observed")
        check(free.generate(8, stop_at_end=False) == full.generate(8, stop_at_end=False), "admitting everything generates the same")
        for x in (free, full, given):
            x.push_text(more, "statistical")
            x.push(m.END, "statistical")
        check(np.array_equal(free.next_log_probs(), full.next_log_probs()), "no restriction, no change")
        refused(lambda: given.push(0), ["origin"], "a policy needs every id's origin")
        check(bc.capabilities is None and m.capabilities is None, "a checkpoint without a library has none")

        # the capability library as a checkpoint section: written by content id, every id verified on load
        lib = qlm.capabilities.Library()
        add = lib.add(json.dumps(ADD))
        lout = os.path.join(tmp, "with-library")
        lid = qlm.write_sections(bc.path, lout, "test", capabilities=lib,
                                 provenance={"capabilities": {"writer": "python/tests/test_composed_load.py",
                                                              "sources": []}})
        lm = qlm.load(lout)
        check(lm.id == lid and lm.capabilities is not None and lm.capabilities.ids() == [add],
              "qlm.load exposes the checkpoint's capability library (model.capabilities)")
        check(lm.capabilities.call(add, [7, 12], 1000, result_bits=64, work_bits=128, store_bits=1 << 16)[0] == [19],
              "a capability loaded from the checkpoint executes")
        check(lm.sections.config("capabilities")["version"] == 1, "the section is config.capabilities, version 1")
        check(lm.predict(TEXT, top=5) == bc.predict(TEXT, top=5), "the library leaves the base predictions unchanged")
        refused(lambda: qlm.BlockModel(lout), ["capabilities/1"], "the base model loader refuses it (not run there)")
        check(lm.capabilities.provenance(add) is None and lm.capability_address is None,
              "a library written without provenance has none; no capability address without the section")

        # promotion provenance and a fitted capability address survive save and load
        succ = qlm.capabilities.promote_template(
            [{"kind": "invoke", "op": add, "operands": [{"input": 0}, {"constant": 0}]}], [1], lib,
            [{"inputs": [n], "output": n + 1} for n in range(8)], domain="integers 0..=7", work=1000,
            store_bits=1 << 12, result_bits=64, work_bits=128, max_steps=1 << 20)
        prov = lib.provenance(succ["id"])
        check(prov is not None and prov["constants"] and prov["composed_from"] == [add],
              "promotion records its provenance (with the constants hash)")
        table = qlm.capabilities.fit_capability_address([(["n:1"], succ["id"]), (["n:2"], add)], 0.5,
                                                        families=["inputs.count"])
        pout = os.path.join(tmp, "with-provenance")
        w = {"writer": "python/tests/test_composed_load.py", "sources": []}
        pid = qlm.write_sections(bc.path, pout, "test", capabilities=lib, capability_address=table,
                                 provenance={"capabilities": w, "capability_address": w})
        pm = qlm.load(pout)
        check(pm.id == pid and sorted(pm.capabilities.ids()) == sorted(lib.ids()),
              "the library with a promoted capability round-trips")
        check(pm.capabilities.provenance(succ["id"]) == prov and pm.capabilities.provenance(add) is None,
              "qlm.load's library exposes the promotion provenance (Library.provenance)")
        check(pm.sections.config("capabilities")["capabilities"] == lm.sections.config("capabilities")["capabilities"]
              | {succ["id"]: pm.sections.config("capabilities")["capabilities"][succ["id"]]},
              "provenance sits outside the capabilities map (content ids unchanged)")
        check(pm.capability_address is not None and pm.capability_address.content_id == table.content_id,
              "qlm.load exposes the capability address (model.capability_address), its content id verified")
        refused(lambda: qlm.BlockModel(pout), ["capability-address/1"], "the base model loader refuses it")
        lone = qlm.capabilities.Library()
        lone.add(json.dumps(ADD))
        refused(lambda: qlm.write_sections(bc.path, os.path.join(tmp, "x"), "test", capabilities=lone,
                                           capability_address=table,
                                           provenance={"capabilities": w, "capability_address": w}),
                ["not in the capabilities section"], "an address naming a capability outside the library is refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
