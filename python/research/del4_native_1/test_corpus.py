"""Driver admission and per-document evidence on synthetic, prepared data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qlm import learn
import fit_n0a as base
import fit_n0a_x as exact


def write(root, name, payload):
    data = payload.encode()
    (root / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def split(root, name, text, ids):
    return dict(text=name, text_sha256=write(root, name, text),
                story_ids_sha256=write(root, name + ".story", ids))


class Corpus(unittest.TestCase):
    def test_prepared_splits_share_vocabulary_and_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pop = dict(statistics=split(root, "stats", "b a <unk>\na", "0\n0"),
                       readout=split(root, "read", "z\nb\na", "1\n2\n2"))
            held = {exact.HELDOUT_ROLE: split(root, "held", "z\nb", "3\n4")}
            with (patch.object(base, "MANIFEST_SHA256", write(root, base.MANIFEST, json.dumps(pop))),
                  patch.object(exact, "HELDOUT_SHA256", write(root, exact.HELDOUT_MANIFEST, json.dumps(held)))):
                # Exercise the actual preflight call site without acquiring any parameters.
                import qlm
                plan = base.run(Path(qlm.__file__).parents[1], root, root / "never-created", False)
                self.assertEqual(plan["limits"]["positions"], 6)
                self.assertFalse((root / "never-created").exists())
                words, stats, rows = learn.readout_corpus(*base.corpus_sources(root), None, 2)
                self.assertEqual((words, stats, rows), (["a", "<unk>", "b"], [[2, 0, 1], [0]], [[[1]], [[2]]]))
                vocab, memory, prefix, train, check = exact.prepared(learn, root, root, 2)
                self.assertEqual((vocab, prefix, train, check), (words, [3], [[[1]]], [[[2]]]))
                self.assertEqual(memory, [[3, 2, 0, 1, 3, 0, 3], [3, 1, 3], [3, 2, 3, 0, 3]])
                write(root, "read.story", "1\n1\n2")
                with self.assertRaises(learn.DigestMismatch):
                    exact.prepared(learn, root, root, 2)
                with self.assertRaises(learn.DigestMismatch):
                    learn.readout_corpus(*base.corpus_sources(root), None, 2)
                pop["readout"] = split(root, "read", "z\nb\na", "1\n2")
                digest = write(root, base.MANIFEST, json.dumps(pop))
                with patch.object(base, "MANIFEST_SHA256", digest):
                    with self.assertRaises(learn.StoryAlignmentError):
                        learn.readout_corpus(*base.corpus_sources(root), None, 2)
                    with self.assertRaises(learn.StoryAlignmentError):
                        exact.prepared(learn, root, root, 2)
                self.assertTrue(issubclass(learn.DigestMismatch, learn.CorpusError))
                self.assertFalse((root / "never-created").exists())
