import tempfile
import unittest
from pathlib import Path

import fit_n0a as f


class FitN0a(unittest.TestCase):
    def test_vocabulary_is_by_count_then_word_and_needs_unk(self):
        self.assertEqual(f.vocabulary([["b", "a", "<unk>"], ["a", "c", "b", "a"]]), ["a", "b", "<unk>", "c"])
        with self.assertRaisesRegex(ValueError, "<unk>"):
            f.vocabulary([["a"]])

    def test_unknown_readout_words_map_to_unk_and_empty_lines_drop(self):
        wid = {"a": 0, "<unk>": 1}
        self.assertEqual(f.encode([["a", "zz"], []], wid), [[0, 1]])

    def test_config_declares_every_format3_key_and_no_legacy_key(self):
        c = f.config(64, 16)
        self.assertEqual(set(c), f.CONFIG_KEYS)
        self.assertIs(c["use_memory"], False)
        self.assertIsNone(c["memory_semantics"])
        for k in ("use_ffn", "role", "requires", "policies"):
            self.assertNotIn(k, c)
        self.assertEqual(sorted(f.POLICIES), sorted(
            ["search", "versions", "identity", "commit", "reweight", "wake", "retention"]))
        self.assertTrue(all(v is None for v in f.POLICIES.values()))

    def test_settings_hold_no_floats(self):
        out = f.decimal_strings({"a": 0.75, "b": [1e-6, 3], "c": True, "d": None})
        self.assertEqual(out, {"a": "0.75", "b": ["1e-06", 3], "c": True, "d": None})
        self.assertEqual(float(out["b"][0]), 1e-6)
        with self.assertRaises(TypeError):
            f.decimal_strings({"x": object()})
        self.assertNotIn("float", repr(type(f.decimal_strings(f.SETTINGS))))

    def test_end_is_a_readout_target_once_per_sentence(self):
        seqs = f.with_end([[1, 2], [3]], 9)
        self.assertEqual(seqs, [[1, 2, 9], [3, 9]])
        with self.assertRaisesRegex(ValueError, "inside"):
            f.with_end([[9, 1]], 9)

    def test_sentence_cap_keeps_the_last_partial_document_separate(self):
        docs = [[["a"], ["b"]], [["a", "b"], ["b"]]]
        wid = {"a": 1, "b": 2, "<unk>": 0}
        self.assertEqual(f.encoded_documents(docs, wid, 3), [[[1], [2]], [[1, 2]]])
        with self.assertRaises(ValueError):
            f.encoded_documents([[[]]], wid)

    def test_population_other_than_the_cleared_one_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / f.MANIFEST).write_text("{}")
            with self.assertRaisesRegex(ValueError, "not the cleared population"):
                f.load_stories(d)

    def test_engine_without_the_api_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            pkg = Path(d) / "qlm"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("ENGINE_REVISION = 'x'\n")
            (pkg / "learn.py").write_text("def embed_ppmi(): pass\n")
            import sys
            saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "qlm" or k.startswith("qlm.")}
            try:
                with self.assertRaisesRegex(RuntimeError, "lacks"):
                    f.engine(d)
            finally:
                sys.path.remove(d)
                for k in [k for k in sys.modules if k == "qlm" or k.startswith("qlm.")]:
                    del sys.modules[k]
                sys.modules.update(saved)


if __name__ == "__main__":
    unittest.main()
