import unittest
from story_files import grouped

import numpy as np

import fit_n0a_x as f


# Independent numerical reference, never imported by either fitting driver.
def objective(theta, B, L, y):
    """Mean NLL of q = softmax(K·B + W·L) and its gradient. B is the base log-probabilities and L is
    log max(memory, floor); both are (positions, V+1). This is the engine's log_linear (mix.rs)."""
    k, w = theta
    z = k * B + w * L
    mx = z.max(axis=1, keepdims=True)
    e = np.exp(z - mx)
    s = e.sum(axis=1, keepdims=True)
    q = e / s
    rows = np.arange(len(y))
    nll = float(np.mean(np.log(s[:, 0]) + mx[:, 0] - z[rows, y]))
    gk = float(np.mean((q * B).sum(axis=1) - B[rows, y]))
    gw = float(np.mean((q * L).sum(axis=1) - L[rows, y]))
    return nll, np.array([gk, gw])


class FitN0aXTest(unittest.TestCase):
    def test_document_boundaries_preserve_the_sentence_encoding(self):
        pop = {"statistics": [[["a"], ["b"]], [["a"]]], "readout": [[["b"]]]}
        wid = {f.base.UNKNOWN: 0, "a": 1, "b": 2}
        self.assertEqual(f.memory_documents(pop, wid, 3), [[1, 3, 2, 3], [1, 3], [2, 3]])
        with self.assertRaisesRegex(ValueError, "inside"):
            f.memory_documents(pop, wid, 2)
        pop["readout"] = [[[]]]
        with self.assertRaisesRegex(ValueError, "empty"):
            f.memory_documents(pop, wid, 3)

    def test_documents_group_whole_stories(self):
        self.assertEqual(grouped(["a b", "c", "d"], ["1", "1", "2"]), [(1, ["a b", "c"]), (2, ["d"])])

    def test_positions_take_whole_stories_within_the_cap(self):
        stories = [[["a", "b"]], [["c"]], [["d", "e", "f"]]]  # 3, 2, 4 positions
        taken, nxt, n = f.take_positions(stories, 5)
        self.assertEqual((len(taken), nxt, n), (2, 2, 5))
        taken, nxt, n = f.take_positions(stories, 5, nxt)
        self.assertEqual((len(taken), nxt, n), (1, 3, 4))
        with self.assertRaisesRegex(ValueError, "no whole story"):
            f.take_positions(stories, 1)

    def test_objective_matches_the_formula_and_its_gradient(self):
        rng = np.random.default_rng(0)
        B = np.log(rng.dirichlet(np.ones(7), 20))
        L = np.log(np.maximum(rng.dirichlet(np.ones(7), 20), f.MIXTURE_FLOOR))
        y = rng.integers(0, 7, 20)
        theta = np.array([0.7, 0.4])
        nll, g = objective(theta, B, L, y)
        z = theta[0] * B + theta[1] * L
        lq = z - np.log(np.exp(z).sum(1, keepdims=True))
        self.assertAlmostEqual(nll, -lq[np.arange(20), y].mean(), places=12)
        eps = 1e-6
        for i in range(2):
            d = np.zeros(2)
            d[i] = eps
            num = (objective(theta + d, B, L, y)[0] - objective(theta - d, B, L, y)[0]) / (2 * eps)
            self.assertAlmostEqual(g[i], num, places=6)

    def test_base_alone_is_the_start(self):
        B = np.log(np.full((3, 4), .25))
        nll, _ = objective(np.array(f.FIT["start"]), B, np.zeros((3, 4)), np.array([0, 1, 2]))
        self.assertAlmostEqual(nll, np.log(4), places=12)


if __name__ == "__main__":
    unittest.main()
