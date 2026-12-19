import unittest

import numpy as np

import storybits_n0 as s


class Mapping(unittest.TestCase):
    def test_words_map_by_spelling_and_end_to_end(self):
        source = ["a", "b", "<unk>", "c"] + ["x"] * (s.SOURCE_END - 4)
        ids, known = s.mapping(source, ["c", "<unk>", "a"])
        self.assertEqual(ids[:4].tolist(), [2, 1, 1, 0])
        self.assertEqual(known[:4].tolist(), [True, False, False, True])
        self.assertEqual((ids[s.SOURCE_END], known[s.SOURCE_END]), (3, True))

    def test_unknown_word_without_unk_is_refused(self):
        with self.assertRaisesRegex(ValueError, "<unk>"):
            s.mapping(["zz"] + ["a"] * (s.SOURCE_END - 1), ["a"])


if __name__ == "__main__":
    unittest.main()
