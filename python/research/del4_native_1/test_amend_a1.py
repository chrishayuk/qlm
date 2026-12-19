import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import amend_a1 as a

AUDIT = Path.home() / "chris-source/qlm-archive/experiments/DEL4/DEL4-native-0-population/overlap-check-2026-12-19/overlap.py"
RUN = "once upon a time there was a little girl named lily who loved"


def toks(s):
    return s.split()


def population(folder, stories):
    d = Path(folder)
    text = "".join(f"{s}\n" for _, lines in stories for s in lines)
    ids = "".join(f"{sid}\n" for sid, lines in stories for _ in lines)
    (d / "readout.txt").write_text(text)
    (d / "readout.txt.story").write_text(ids)
    manifest = {"readout": dict(text="readout.txt", story_ids_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                                text_sha256=hashlib.sha256(text.encode()).hexdigest()),
                "statistics": {"text": "statistics.txt"}}
    (d / a.MANIFEST).write_text(json.dumps(manifest))
    return d


def digest(d):
    return hashlib.sha256((d / a.MANIFEST).read_bytes()).hexdigest()


class AmendA1(unittest.TestCase):
    def test_drops_whole_stories_only(self):
        with tempfile.TemporaryDirectory() as folder:
            d = population(folder, [(1, ["a b", RUN + " x"]), (2, ["c d"]), (3, ["e", "f"])])
            entry, _ = a.amend(d, toks, {tuple(RUN.split())}, manifest_sha256=digest(d))
            self.assertEqual((d / "readout-a1.txt").read_text(), "c d\ne\nf\n")
            self.assertEqual((d / "readout-a1.txt.story").read_text(), "2\n3\n3\n")
            m = entry["amendment"]
            self.assertEqual((m["dropped_stories"], m["dropped_sentences"], m["dropped_story_ids"]), (1, 2, [1]))
            self.assertEqual((entry["stories"], entry["first_id"], entry["last_id"]), (2, 2, 3))
            self.assertEqual(m["excluded_runs_found"], 1)
            # the original slice and manifest are untouched
            self.assertEqual(json.loads((d / a.MANIFEST).read_text())["readout"]["text"], "readout.txt")
            self.assertEqual(json.loads((d / a.AMENDED_MANIFEST).read_text())["statistics"], {"text": "statistics.txt"})

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            d = population(folder, [(2, ["a"]), (1, ["b"])])
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                a.amend(d, toks, {tuple(RUN.split())}, manifest_sha256=digest(d))
        with tempfile.TemporaryDirectory() as folder:
            d = population(folder, [(1, ["a"])])
            (d / "readout.txt").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "manifest"):
                a.amend(d, toks, {tuple(RUN.split())}, manifest_sha256=digest(d))
        with tempfile.TemporaryDirectory() as folder:
            d = population(folder, [(1, ["a"])])
            a.amend(d, toks, {tuple(RUN.split())}, manifest_sha256=digest(d))
            with self.assertRaises(FileExistsError):
                a.amend(d, toks, {tuple(RUN.split())}, manifest_sha256=digest(d))
            runs = Path(folder) / "runs"
            for bad in ("a b c\n", ""):
                runs.write_text(bad)
                with self.assertRaises(ValueError):
                    a.read_runs(runs)
            with self.assertRaisesRegex(ValueError, "not the audited"):
                a.audit_tokeniser(runs)

    def test_audit_tokeniser_masks_like_the_audit(self):
        if not AUDIT.exists():
            self.skipTest("audit not on this host")
        t = a.audit_tokeniser(AUDIT)
        self.assertEqual(t("Lily had 3 apples, then twenty."), ["@", "had", "#", "apples", "then", "#"])


if __name__ == "__main__":
    unittest.main()
