import unittest

import capown_n0 as c


class CapOwnTest(unittest.TestCase):
    def rows(self):
        r = []
        for x, y in [(3, 5)]:
            for first, second in [("A", "B"), ("B", "A")]:
                for who in ["A", "B"]:
                    r.append(dict(first=first, second=second, who=who, x=x, y=y, gold=str(x if who == first else y)))
        return r

    def test_prompt_is_owners_template(self):
        self.assertEqual(c.prompt(dict(first="Lily", second="Tom", who="Lily", x=3, y=5)),
                         "Question: Lily has 3 apples. Tom has 5 apples. How many apples does Lily have?\nAnswer:")

    def test_score_counts_individual_pairs_and_returns(self):
        rows = self.rows()
        s = c.score(rows, ["3", "5\nmore", "15", "8"])
        self.assertEqual((s["individual"], s["pairs_j_j2"], s["product_returns"], s["sum_returns"]), (2, 0, 1, 1))
        s = c.score(rows, ["3", "5", "5", "3"])
        self.assertEqual((s["individual"], s["pairs_j_j2"]), (4, 2))


if __name__ == "__main__":
    unittest.main()
