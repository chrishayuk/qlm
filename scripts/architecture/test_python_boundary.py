import unittest
from unittest.mock import patch
from python_boundary import check, ids, sites, retirement_errors, BASE, EXACT, NATIVE, DEBT


class Boundary(unittest.TestCase):
    def test_unicode_filename_is_checked_without_git_quoting(self):
        path = "scripts/π.py"
        def listing(command, *args):
            if command == "diff":
                return path + "\0" if "-z" in args else '"scripts/\\317\\200.py"'
            if command == "ls-tree":
                return ""
            if args == ("HEAD:" + path,):
                return "import numpy as np\nnp.log(x)"
            return "0 open, 8 retired"
        with patch("python_boundary.git", side_effect=listing):
            with self.assertRaisesRegex(SystemExit, "π.py adds Python model operations"):
                check("base")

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

    def test_an_open_vocabulary_made_beside_a_writer(self):
        for made in ("import qlm\nv = qlm.block.SpellVocab(9, 8, 'ab', 2)",
                     "from qlm.block import SpellVocab as V\nv = V(9, 8, 'ab', 2)"):
            found = sites("python/tests/build.py", made + "\nqlm.block.write_sections(out)")
            self.assertEqual(found, {"qlm.block.SpellVocab": 1})
            self.assertFalse(sites("python/tests/read.py", made))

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

    def test_review_of_already_integrated_replacements(self):
        # Self-contained so removing drivers in future does not break the fixtures.
        sources = {
            BASE: "learn.readout_corpus(); learn.native_readout()",
            EXACT: "learn.exact_corpus(); learn.native_mixture()",
            "crates/qlm-python/src/native_fit.rs": """
fn native_readout() { native::readout() }
fn native_mixture() { native::mixture() }
fn readout_corpus() { corpus::readout() }
fn exact_corpus() { corpus::exact() }
""",
            "crates/qlm-block/src/fit/native.rs": "pub fn readout() {} pub fn mixture() {}",
            "crates/qlm-block/src/fit/corpus.rs": "pub fn readout() {} pub fn exact() {}",
        }

        def read(path):
            return sources.get(path, "")

        ids = {f"PY-{i:02}" for i in range(1, 7)}
        self.assertFalse(list(retirement_errors(ids, read, read)))
        for item in ("PY-07", "PY-08", "PY-09"):
            self.assertTrue(list(retirement_errors({item}, read, read)))
        for path, old in [(BASE, "learn.native_readout"), (EXACT, "learn.native_mixture"),
                          ("crates/qlm-python/src/native_fit.rs", "native::mixture"),
                          ("crates/qlm-block/src/fit/native.rs", "pub fn readout")]:
            def broken(p):
                return read(p).replace(old, "missing") if p == path else read(p)
            for before, after in [(broken, broken), (read, broken), (broken, read)]:
                self.assertTrue(list(retirement_errors({"PY-03"}, before, after)), path)
        for stale in ("m.states(rows)", "import story_files", "from integrity import check"):
            def remaining(p):
                return read(p) + ("\n" + stale if p == EXACT else "")
            self.assertTrue(list(retirement_errors({"PY-03"}, remaining, remaining)))
        self.assertTrue(list(retirement_errors(ids, lambda _: "", lambda _: "")))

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
