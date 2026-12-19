import unittest
from unittest.mock import patch
from python_boundary import check, ids, sites, retirement_errors, BASE, EXACT, NATIVE, DEBT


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

    def test_retirement_requires_the_matching_deletion_in_each_driver(self):
        before = lambda path: "m.states(d)\nother()"
        for after in (lambda path: "m.states(d)", lambda path: "" if path == BASE else "m.states(d)"):
            self.assertTrue(list(retirement_errors({"PY-03"}, before, after)))
        self.assertFalse(list(retirement_errors({"PY-03"}, before, lambda path: "engine.fit(d)")))
        self.assertTrue(list(retirement_errors({"PY-06"}, before, lambda path: "")))
        with patch("python_boundary.git", side_effect=["", DEBT, "1 open, 7 retired\n| PY-01 | first |", ""]):
            with self.assertRaisesRegex(SystemExit, "New Python debt"):
                check("base")

    def test_new_paths_helpers_and_aliases(self):
        source = """import mlx.core as mx
import jax.numpy as jnp
from numpy import logaddexp as add
import autograd as ag
mx.exp(x)
jnp.dot(a,b)
add(a,b)
ag.grad(f)
"""
        for root in ("bench/", "benchmarks/", "python/examples/", "scripts/", "", NATIVE):
            for filename in ("build_n0a.py", "helper.py"):
                self.assertEqual(len(sites(root + filename, source)), 4)
        self.assertTrue(sites(EXACT, "import numpy as np\nnp.log(x)"))

    def test_reference_paths_are_explicit_and_writers_are_checked(self):
        code = "import numpy as np\nnp.log(x)"
        path = "crates/qlm-block/tests/fixtures/reference.py"
        self.assertFalse(sites(path, code))
        self.assertTrue(sites(path, code + "\nqlm.block.write_sections(parts)"))
        self.assertTrue(sites("control_x.py", code))

    def test_verification_and_rust_calls(self):
        self.assertFalse(sites(NATIVE + "control_x.py", "import numpy as np\nnp.log(m.dist(history))"))
        self.assertFalse(sites("fit_x.py", "# np.exp(x)\nqlm.learn.embed_ppmi(data)"))


if __name__ == "__main__":
    unittest.main()
