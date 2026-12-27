"""Loading a checkpoint with composition sections: the base model loader refuses it (it would run the base alone and
ignore the composition), an explicit base-only load runs the base, and ``qlm.load(path).session()`` runs the
composition. Self-contained: the composed checkpoint is the small native model the test writes with an exact memory
composed onto it (native_fixture.composed), beside the same model without it; an open vocabulary is composed onto that
model in memory (native_fixture.spell_composition) and spells an out-of-vocabulary word. A format 3 checkpoint holds
language-only models: the native writer refuses the capability library (capabilities/1) and the capability address
(capability-address/1) as sections, with nothing written, and the library, its promotion provenance and the address
are checked in memory.

With --published, the same loader contract runs on sections written onto the published checkpoint bc (a historical
format 2 model, downloaded and verified into $QLM_HOME): the spell section, and the capability library and address as
sections, exposed by ``qlm.load(path).capabilities`` and ``qlm.load(path).capability_address`` (make
test-py-registry).

    python python/tests/test_composed_load.py
    QLM_HOME=$(mktemp -d) python python/tests/test_composed_load.py --published
"""
import json, os, shutil, sys, tempfile

import numpy as np
import qlm
from native_fixture import CREATED, composed, native, spell_composition, written
from qlm.session import Session

FAILS = []
TEXT = "the dog ran to the"
# the native model's vocabulary: every word the checks push, and the unknown token the open vocabulary spells
WORDS = ["the", "dog", "ran", "to", "park", ".", "she", "had", "a", "ball", "cat", "sat", "on", "mat", "<unk>"]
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
    """The loader contract on the native model with an exact memory composed onto it."""
    base_path, out = written(tmp, words=WORDS), composed(tmp, WORDS)
    plain = qlm.load(base_path)
    v = plain.engine.v
    cid = json.load(open(os.path.join(out, "manifest.json")))["checkpoint_id"]

    # the base checkpoint loads as before
    base = qlm.BlockModel(base_path)
    check(base.id == plain.id, "the base checkpoint loads with qlm.BlockModel")

    # the base model loader refuses the composed checkpoint, naming what it would ignore and the ways to load it
    refused(lambda: qlm.BlockModel(out), ["composed checkpoint refused", "exact-memory/1", "mixture/1", "composition/1",
                                          "session()", "base_only=True"],
            "qlm.BlockModel refuses a composed checkpoint")

    # an explicit base-only load: the base model, its predictions exactly the base checkpoint's
    b = qlm.BlockModel(out, base_only=True)
    check(b.id == cid and b.v == v, "qlm.BlockModel(path, base_only=True) loads the composed checkpoint's base")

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
    # an admission policy passes through prompt, scored and generated text (this base model has no story reader, so
    # no policy changes its predictions; test_story_features.py and the Rust tests check the effect)
    text, more = "the dog ran to the park . she had a ball .", "the cat sat on the mat ."
    every = {"observed": "all", "statistical": "all"}
    free, full, given = m.session(200), m.session(200, admission={"memory": every}), \
        m.session(200, admission={"memory": {"observed": "all"}})
    for x in (free, full, given):
        x.push_text(text)
        x.push(m.END, "observed")
    check(free.generate(8, stop_at_end=False) == full.generate(8, stop_at_end=False), "admitting everything generates the same")
    for x in (free, full, given):
        x.push_text(more, "statistical")
        x.push(m.END, "statistical")
    check(np.array_equal(free.next_log_probs(), full.next_log_probs()), "no restriction, no change")
    refused(lambda: given.push(0), ["origin"], "a policy needs every id's origin")
    check(plain.capabilities is None and m.capabilities is None and m.capability_address is None,
          "a checkpoint without a library has none, and no capability address")
    return plain


def open_vocabulary(plain):
    """An open vocabulary composed onto the native model in memory: the session spells an out-of-vocabulary word."""
    comp, voc = spell_composition(plain)
    s = Session(plain, comp, 200)
    ids = plain.encode(TEXT) + list(voc.spell("zorblat"))
    for t in ids:
        s.push(t, "observed")
    check(voc.spell_id in ids and s.ids == ids, "the session takes a spelled out-of-vocabulary word (the spell stage runs)")
    lp = np.asarray(s.next_log_probs())
    check(lp.shape == (voc.n_vocab,) and abs(float(np.logaddexp.reduce(lp))) < 1e-9,
          f"the session's next distribution covers the extended vocabulary ({voc.n_vocab} ids) and sums to 1")


def capabilities(tmp):
    """The capability library, its promotion provenance and the capability address, in memory; the native writer
    refuses both as sections (format 3 holds language-only models until the read is wired), with nothing written."""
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
    refused(lambda: qlm.block.write_sections(None, bad, CREATED, native=native(WORDS), capabilities=lib,
                                             provenance={"capabilities": w}),
            ["capabilities", "format 3 holds language-only models"], "the native writer refuses a capability library")
    refused(lambda: qlm.block.write_sections(None, bad, CREATED, native=native(WORDS), capabilities=lib,
                                             capability_address=table,
                                             provenance={"capabilities": w, "capability_address": w}),
            ["format 3 holds language-only models"], "and a capability address")
    check(not os.path.exists(bad), "no refusal wrote anything")


def main():
    tmp = tempfile.mkdtemp()
    try:
        plain = loader(tmp)
        open_vocabulary(plain)
        capabilities(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if sys.argv[1:] == ["--published"]:
        published()
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


def published():
    """On the published checkpoint bc (format 2, from the registry): the sections a format 3 checkpoint cannot yet
    hold, written onto it and loaded (spell/1 with composition/1, capabilities/1, capability-address/1)."""
    bc = qlm.load("bc")
    v = bc.engine.v
    # Include every letter in the fixture, including non-ASCII vocabulary.
    words = [w for w in bc.vocab if w.isalpha()]
    alphabet = "abcdefghijklmnopqrstuvwxyz?"
    alphabet += "".join(sorted(set("".join(words)) - set(alphabet)))
    voc = qlm.SpellVocab(v + 1, bc.index["<unk>"], alphabet, alphabet.index("?"))
    ng = qlm.CharNgram.count(words, 3, voc)
    spell = qlm.block.SpellData(voc, ng, lam=0.5, half=2.0, beta=1.0, max_len=12)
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
        free, full, given = m.session(200), m.session(200, admission={"memory": every}), \
            m.session(200, admission={"memory": {"observed": "all"}})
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




if __name__ == "__main__":
    main()
