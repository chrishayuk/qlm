"""2-D arrays handed to the engine are read in row-major order only (no research data needed). numpy also calls a
Fortran-ordered array contiguous, and the binding used to read its memory as rows: a table written to a checkpoint
from one held other values, silently (pre-training's NC-013b, 14 Dec 2026). Every 2-D float array is now refused
unless C-contiguous; the same values in C order are accepted.

A native (format 3) model's arrays take the other safe course: they are stored through numpy, which knows the
order, so a Fortran-ordered or transposed table is accepted and gives the same checkpoint, value for value, as its
C-ordered copy. That needs no published checkpoint.

    python -m pytest python/tests/test_array_layout.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

import qlm

from native_fixture import CREATED, fitted, native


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



TABLES = ("ein", "eq1", "m", "w")


def test_a_native_write_stores_a_table_of_any_order_exactly():
    orders = {
        "C": np.ascontiguousarray,
        "Fortran": np.asfortranarray,
        "transposed view": lambda a: np.ascontiguousarray(a.T).T,
    }
    tmp = tempfile.mkdtemp()
    try:
        base = fitted(tmp)  # the Rust fit's model, whose base parts are read back and written again
        source = native(base)["arrays"]
        ids, first = {}, {}
        for name, order in orders.items():
            model = native(base)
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
        other = native(base)
        other["arrays"]["ein"] = np.ascontiguousarray(other["arrays"]["ein"].T.reshape(other["arrays"]["ein"].shape))
        changed = qlm.block.write_sections(None, os.path.join(tmp, "other"), CREATED, provenance={}, native=other)
        assert changed != ids["C"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    # run as a script (the qualification suite): pytest's own summary ("1 passed") is the verdict
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
