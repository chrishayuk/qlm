import unittest

import numpy as np

import control_x as c
from test_fit_n0a_x import objective
import fit_n0a_x as fx


class ControlXTest(unittest.TestCase):
    def test_harness_formula_agrees_with_the_independent_reference(self):
        rng = np.random.default_rng(1)
        B = np.log(rng.dirichlet(np.ones(6), 5))
        M = rng.dirichlet(np.ones(6), 5)
        y = rng.integers(0, 6, 5)
        k, w = .8, .3
        mine = np.array([c.log_linear(B[i], M[i], k, w, fx.MIXTURE_FLOOR)[y[i]] for i in range(5)])
        nll, _ = objective(np.array([k, w]), B, np.log(np.maximum(M, fx.MIXTURE_FLOOR)), y)
        self.assertAlmostEqual(-mine.mean(), nll, places=12)

    def test_formula_is_normalised(self):
        lq = c.log_linear(np.log(np.full(4, .25)), np.array([.7, .1, .1, .1]), .6, .4, 1e-30)
        self.assertAlmostEqual(np.exp(lq).sum(), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
