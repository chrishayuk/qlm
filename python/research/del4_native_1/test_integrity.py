import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import integrity as g


def checkpoint(folder, arrays, provenance=None):
    d = Path(folder)
    (d / "arrays").mkdir(parents=True)
    entries = {}
    for name, a in arrays.items():
        f = d / "arrays" / f"{name}.npy"
        np.save(f, a)
        entries[name] = dict(file=f"arrays/{name}.npy", sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (d / "manifest.json").write_text(json.dumps(dict(arrays=entries, provenance=provenance or {})))
    return d


class Integrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = checkpoint(self.root / "ref", {"ein": np.arange(6.0).reshape(3, 2), "w": np.ones(4)})

    def tearDown(self):
        self.tmp.cleanup()

    def test_fresh_checkpoint_passes(self):
        n = checkpoint(self.root / "n", {"ein": np.arange(6.0).reshape(3, 2) + 0.5, "w": np.zeros(4)},
                       {"sources": [{"path": "stats.txt", "sha256": "00"}]})
        r = g.check(n, [self.ref])
        self.assertTrue(r["passed"], r)

    def test_copied_array_and_rows_fail(self):
        n = checkpoint(self.root / "n", {"x": np.ones(4), "e": np.array([[9.0, 9.0], [2.0, 3.0]])})
        found = g.check(n, [self.ref])["inherited_arrays"]
        self.assertIn(("x", str(self.ref), "w", "array"), found)
        self.assertIn(("e", str(self.ref), "ein", "row 1->1"), found)

    def test_zero_rows_do_not_count(self):
        n = checkpoint(self.root / "n", {"e": np.zeros((2, 2))})
        z = checkpoint(self.root / "z", {"e": np.zeros((3, 2)) + np.array([[0, 0], [1, 1], [0, 0]])})
        self.assertEqual(g.check(n, [z])["inherited_arrays"], [])

    def test_construction_constant_rows_do_not_count(self):
        ref = checkpoint(self.root / "r2", {"eq1": np.array([[0.3, 0.4, 1.0], [0.0, 0.0, 1.0]])})
        n = checkpoint(self.root / "n2", {"eq1": np.array([[0.6, 0.1, 1.0], [0.0, 0.0, 1.0]])})
        self.assertEqual(g.check(n, [ref])["inherited_arrays"], [])
        copied = checkpoint(self.root / "n3", {"eq1": np.array([[0.3, 0.4, 1.0], [0.0, 0.0, 1.0]])})
        self.assertIn(("eq1", str(ref), "eq1", "row 0->0"), g.check(copied, [ref])["inherited_arrays"])

    def test_inherited_provenance_fails(self):
        ref_w = json.loads((self.ref / "manifest.json").read_text())["arrays"]["w"]["sha256"]
        n = checkpoint(self.root / "n", {"a": np.full(2, 7.0)},
                       {"deps": [{"path": "x", "sha256": ref_w}, {"path": "data/embed-100000-svd-64.npz", "sha256": "11"}]})
        r = g.check(n, [self.ref], ["embed-100000"])
        self.assertFalse(r["passed"])
        self.assertEqual([f[2] for f in r["inherited_provenance"]], ["reference sha256", "forbidden path 'embed-100000'"])

    def test_tampered_array_is_refused(self):
        (self.ref / "arrays" / "w.npy").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "sha256"):
            g.arrays(self.ref)

    def test_a_load_that_succeeds_fails_the_refusal_check(self):
        pkg = self.root / "pkg" / "qlm"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("def load(p):\n    if 'bad' in p:\n        raise ValueError('format 2 refused')\n")
        self.assertEqual(g.refused(pkg.parent, "bad"), (True, "ValueError: format 2 refused"))
        self.assertEqual(g.refused(pkg.parent, "fine"), (False, ""))
        n = checkpoint(self.root / "n", {"a": np.full(2, 7.0)})
        self.assertFalse(g.check(n, [self.ref], refusals=[(pkg.parent, "fine")])["passed"])


if __name__ == "__main__":
    unittest.main()
