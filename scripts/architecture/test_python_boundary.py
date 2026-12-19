import unittest
from unittest.mock import patch
from python_boundary import check, ids, sites, removed_code, DEBT


class Boundary(unittest.TestCase):
    def test_aliases_and_writer_outside_fit_driver(self):
        code = """from scipy.optimize import minimize as solve
import numpy as xp
solve(loss, start)
x = xp.exp(a @ b)
model.states(rows)
qlm.block.write_sections(out)
"""
        self.assertEqual(sites("python/research/build.py", code),
                         {"scipy.optimize.minimize": 1, "numpy.exp": 1,
                          "matrix product": 1, "model.states": 1})

    def test_call_counts_and_replacement(self):
        old = sites("fit_x.py", "m.states(d)")
        new = sites("fit_x.py", "m.states(d)\nm.states(e)\nm.dist(d)")
        self.assertEqual(new - old, {"m.states": 1, "m.dist": 1})
        self.assertEqual(ids("| PY-08 | example |"), {"PY-08"})

    def test_retirement_needs_deletion_and_growth_is_blocked(self):
        self.assertFalse(removed_code("m.states(d)  # old", "m.states( d )"))
        self.assertTrue(removed_code("m.states(d)", "engine.fit(d)"))
        before = "**1 open, 0 retired**\n| PY-01 | first |"
        with patch("python_boundary.git", side_effect=["", DEBT, "**0 open, 1 retired**", before, ""]):
            with self.assertRaisesRegex(SystemExit, "without a Python deletion"):
                check("base")
        with patch("python_boundary.git", side_effect=["", DEBT, before, ""]):
            with self.assertRaisesRegex(SystemExit, "New Python debt"):
                check("base")

    def test_verification_and_rust_calls(self):
        self.assertFalse(sites("control_x.py", "import numpy as np\nnp.log(m.dist(history))"))
        self.assertFalse(sites("fit_x.py", "# np.exp(x)\nqlm.learn.embed_ppmi(data)"))


if __name__ == "__main__":
    unittest.main()
