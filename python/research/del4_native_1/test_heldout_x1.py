import unittest

import heldout_x1 as h


class HeldoutTest(unittest.TestCase):
    def test_disjoint_from_native0_slices(self):
        self.assertTrue(h.disjoint(h.HELDOUT))

    def test_overlap_is_detected(self):
        name = h.HELDOUT[0]
        self.assertFalse(h.disjoint((name, "x", 29000, 31000)))
        self.assertTrue(h.disjoint(("other.txt", "x", 20000, 30000)))


if __name__ == "__main__":
    unittest.main()
