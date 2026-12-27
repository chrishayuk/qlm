"""2-D arrays handed to the engine are read in row-major order only (no research data needed). numpy also calls a
Fortran-ordered array contiguous, and the binding used to read its memory as rows: a table written to a checkpoint
from one (`write_sections`, readout_rows) held other values, silently (pre-training's NC-013b, 14 Dec 2026). Every
2-D float array is now refused unless C-contiguous; the same values in C order are accepted.

The checkpoint path itself is covered too: `write_sections` with a readout_rows table built Fortran-ordered is
refused and writes nothing; built C-ordered, the stored table equals the source exactly. The base is the published
checkpoint `bc` (downloaded and verified into $QLM_HOME, as test_composed_load.py).

A native (format 3) model's arrays take the other safe course: they are stored through numpy, which knows the
order, so a Fortran-ordered or transposed table is accepted and gives the same checkpoint, value for value, as its
C-ordered copy. That needs no published checkpoint.

    QLM_HOME=$(mktemp -d) python -m pytest python/tests/test_array_layout.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

import qlm

from test_native_write import CREATED, native


def test_a_fortran_ordered_matrix_is_refused_and_its_c_ordered_copy_accepted():
    emb = np.arange(12.0).reshape(4, 3)
    content = np.ones(4, dtype=bool)
    qlm.transitional.Comparison(emb, content, tau=0.4, normalize=False)
    f = np.asfortranarray(emb)
    assert f.flags["F_CONTIGUOUS"] and not f.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError, match="C-contiguous"):
        qlm.transitional.Comparison(f, content, tau=0.4, normalize=False)
    # a transposed view is Fortran-ordered too
    with pytest.raises(ValueError, match="C-contiguous"):
        qlm.transitional.Comparison(np.arange(12.0).reshape(3, 4).T, content, tau=0.4, normalize=False)
    qlm.transitional.Comparison(np.ascontiguousarray(f), content, tau=0.4, normalize=False)



def test_write_sections_refuses_a_fortran_ordered_table_and_stores_a_c_ordered_one_exactly():
    bc = qlm.load("bc")
    v1 = bc.engine.v + 1
    rng = np.random.default_rng(7)
    # the shape that hit NC-013b: a table made by column selection and scaling, so Fortran-ordered
    u = rng.standard_normal((5, v1))
    f = u[[3, 0, 4], :].T * np.sqrt([2.0, 1.0, 0.5])
    assert f.flags["F_CONTIGUOUS"] and not f.flags["C_CONTIGUOUS"]
    c = np.ascontiguousarray(f)
    w = np.ascontiguousarray(rng.standard_normal((3, v1)))

    def rows(table):
        return {"before": bc.engine.v, "tables": {"e": table}, "terms": [{"parts": [("e", 1)], "w": w}]}

    prov = {"readout_rows": {"writer": "python/tests/test_array_layout.py", "sources": []}}
    tmp = tempfile.mkdtemp()
    try:
        bad = os.path.join(tmp, "bad")
        with pytest.raises(ValueError, match="C-contiguous"):
            qlm.block.write_sections(bc.path, bad, "test", provenance=prov, readout_rows=rows(f))
        assert not os.path.exists(bad), "a refused write leaves nothing behind"
        good = os.path.join(tmp, "good")
        qlm.block.write_sections(bc.path, good, "test", provenance=prov, readout_rows=rows(c))
        stored = np.load(os.path.join(good, "arrays", "readout_rows_table_e.npy"))
        assert stored.shape == f.shape and np.array_equal(stored, f), "the stored table is the source, value for value"
        assert np.array_equal(np.load(os.path.join(good, "arrays", "readout_rows_term_0.npy")), w)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

TABLES = ("ein", "eq1", "m", "w")


def test_a_native_write_stores_a_table_of_any_order_exactly():
    orders = {
        "C": np.ascontiguousarray,
        "Fortran": np.asfortranarray,
        "transposed view": lambda a: np.ascontiguousarray(a.T).T,
    }
    source = native()["arrays"]
    tmp = tempfile.mkdtemp()
    try:
        ids, first = {}, {}
        for name, order in orders.items():
            model = native()
            for k in TABLES:
                model["arrays"][k] = order(model["arrays"][k])
            if name != "C":
                assert not any(model["arrays"][k].flags["C_CONTIGUOUS"] for k in TABLES)
            out = os.path.join(tmp, name.replace(" ", "-"))
            ids[name] = qlm.block.write_sections(None, out, CREATED, provenance={}, native=model)
            for k in TABLES:
                stored = np.load(os.path.join(out, "arrays", k + ".npy"))
                assert np.array_equal(stored, source[k]), f"{name}: {k} is stored value for value"
            first[name] = np.asarray(qlm.load(out).engine.story_session(4).next_log_probs())
        assert len(set(ids.values())) == 1, "one model, one checkpoint id, whatever the order it was handed in"
        assert all(np.array_equal(first["C"], row) for row in first.values()), "and one prediction"
        # the check can fail: a table whose values differ is another checkpoint
        other = native()
        other["arrays"]["ein"] = np.ascontiguousarray(other["arrays"]["ein"].T.reshape(other["arrays"]["ein"].shape))
        changed = qlm.block.write_sections(None, os.path.join(tmp, "other"), CREATED, provenance={}, native=other)
        assert changed != ids["C"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    # run as a script (the qualification suite): pytest's own summary ("1 passed") is the verdict
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
