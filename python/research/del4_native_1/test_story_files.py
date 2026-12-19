import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import amend_a1
import fit_n0a
import fit_n0a_x
from story_files import DigestMismatch, PopulationError, StoryAlignmentError, checked_stories, grouped


class StoryFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = self.root / "sample.story"
        (self.root / "sample").write_bytes(b"first\nsecond\n")
        self.ids.write_bytes(b"1\n2\n")
        self.entry = dict(text="sample", text_sha256=fit_n0a.sha256(self.root / "sample"),
                          story_ids_sha256=fit_n0a.sha256(self.ids))

    def manifest(self, name):
        raw = json.dumps({role: self.entry for role in ("statistics", "readout", fit_n0a_x.HELDOUT_ROLE)}).encode()
        (self.root / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def test_regrouping_is_rejected_in_both_drivers_and_before_amendment_output(self):
        pop = self.manifest(fit_n0a.MANIFEST)
        held = self.manifest(fit_n0a_x.HELDOUT_MANIFEST)
        self.manifest(amend_a1.MANIFEST)
        with patch.object(fit_n0a, "MANIFEST_SHA256", pop), patch.object(fit_n0a_x, "HELDOUT_SHA256", held):
            self.assertEqual(fit_n0a.load_population(self.root)["statistics"], [["first"], ["second"]])
            self.assertEqual(fit_n0a_x.heldout_stories(self.root), [[["first"]], [["second"]]])
            self.ids.write_bytes(b"1\n1\n")
            before = set(self.root.iterdir())
            for read in (fit_n0a.load_population, fit_n0a_x.heldout_stories,
                         lambda d: amend_a1.amend(d, str.split, set())):
                with self.assertRaisesRegex(DigestMismatch, "story IDs"):
                    read(self.root)
            self.assertEqual(set(self.root.iterdir()), before)

    def test_valid_hash_does_not_authorise_truncation(self):
        for raw in (b"1\n", b"1\n2\n3\n"):
            self.ids.write_bytes(raw)
            self.entry["story_ids_sha256"] = fit_n0a.sha256(self.ids)
            with self.assertRaises(StoryAlignmentError):
                checked_stories(self.root, self.entry, "sample")

    def test_missing_hash_file_and_invalid_ids(self):
        del self.entry["story_ids_sha256"]
        with self.assertRaises(DigestMismatch):
            checked_stories(self.root, self.entry, "sample")
        self.ids.unlink()
        with self.assertRaises(PopulationError):
            checked_stories(self.root, self.entry, "sample")
        for ids in (["1", ""], ["2", "1"], ["1", "x"]):
            with self.assertRaises(StoryAlignmentError):
                grouped(["a", "b"], ids)
