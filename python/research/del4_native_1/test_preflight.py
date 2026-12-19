import hashlib
import tempfile
import unittest
from pathlib import Path

import preflight as p


class Preflight(unittest.TestCase):
    def read(self, ids, text="a\nb\nc"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "text"
            path.write_text(text)
            path.with_suffix(".story").write_text(ids)
            return list(p.stories(path, 1, 4, [hashlib.sha256(), hashlib.sha256()]))

    def test_boundaries(self):
        self.assertEqual(self.read("1\n1\n3"), [(1, ("a", "b")), (3, ("c",))])

    def test_invalid_sources(self):
        for ids in ("1\n2", "1\n2\n4", "2\n1\n3", "1\n2\n3\n3"):
            with self.assertRaises(ValueError):
                self.read(ids)
        with self.assertRaises(ValueError):
            self.read("", "")

    def test_position_limit_counts_sentence_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, low, _ in p.FILES:
                path = Path(folder) / name
                path.parent.mkdir(parents=True)
                path.write_text(f"story {low}\nend")
                Path(str(path) + ".story").write_text(f"{low}\n{low}")
            self.assertEqual(len(p.audit(Path(folder), 5)), 2)
            with self.assertRaisesRegex(ValueError, "needs 5 positions"):
                p.audit(Path(folder), 4)

    def test_duplicate_content(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, low, _ in p.FILES:
                path = Path(folder) / name
                path.parent.mkdir(parents=True)
                path.write_text("same text")
                Path(str(path) + ".story").write_text(str(low))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                p.audit(Path(folder))

    def test_revision_bound_reports(self):
        evidence = {g: dict(passed=True, revision="abc", report="review") for g in p.GATES}
        self.assertEqual(p.blockers(evidence, "abc"), [])
        self.assertEqual(p.blockers(evidence, "def"), list(p.GATES))
        for g in p.GATES:
            for bad in (None, {}, dict(evidence[g], passed=1), dict(evidence[g], report=" ")):
                self.assertEqual(p.blockers({**evidence, g: bad}, "abc"), [g])
        with self.assertRaises(ValueError):
            p.blockers({"unexpected": {}}, "abc")
