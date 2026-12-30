"""2-D arrays handed to the engine are read in row-major order only (no research data needed). numpy also calls a
Fortran-ordered array contiguous, and the binding used to read its memory as rows: a table saved from one held other
values, silently (pre-training's NC-013b, 14 Dec 2026). Every 2-D float array is now refused
unless C-contiguous; the same values in C order are accepted.

    python -m pytest python/tests/test_array_layout.py
"""
import sys

import numpy as np
import pytest

import qlm


def test_a_fortran_ordered_matrix_is_refused_and_its_c_ordered_copy_accepted():
    x = np.arange(12.0).reshape(4, 3)
    targets = np.array([0, 1, 0, 1])
    weights = np.zeros((4, 2))
    loss, _ = qlm.learn.linear_nll_grad(x, targets, weights)
    f = np.asfortranarray(x)
    assert f.flags["F_CONTIGUOUS"] and not f.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError, match="C-contiguous"):
        qlm.learn.linear_nll_grad(f, targets, weights)
    # a transposed view is Fortran-ordered too
    with pytest.raises(ValueError, match="C-contiguous"):
        qlm.learn.linear_nll_grad(np.arange(12.0).reshape(3, 4).T, targets, weights)
    assert qlm.learn.linear_nll_grad(np.ascontiguousarray(f), targets, weights)[0] == loss


if __name__ == "__main__":
    # run as a script (the qualification suite): pytest's own summary ("1 passed") is the verdict
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
