"""Loading a checkpoint with composition sections: the base model loader refuses it (it would run the base alone and
ignore the composition), an explicit base-only load runs the base, and ``qlm.load(path).session()`` runs the
composition. The composed checkpoint is written here: the published checkpoint ``bc`` (downloaded and verified into
$QLM_HOME) with an open vocabulary (spell section) composed onto it. Self-contained: no research data.

    QLM_HOME=$(mktemp -d) python python/tests/test_composed_load.py
"""
import os, shutil, sys, tempfile

import numpy as np
import qlm

FAILS = []
TEXT = "the dog ran to the"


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
    voc = qlm.SpellVocab(v + 1, bc.index["<unk>"], "abcdefghijklmnopqrstuvwxyz?", 26)
    ng = qlm.CharNgram.count([w for w in bc.vocab if w.isalpha()], 3, voc)
    spell = qlm.SpellSession(voc, ng, lam=0.5, half=2.0, beta=1.0, max_len=12)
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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
