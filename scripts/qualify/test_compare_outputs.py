"""The output comparison maps moved node ids in the listed fields and nothing else.

    python3 -m unittest discover -s scripts/qualify -p 'test_*.py'
"""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare_outputs import Different, compare  # noqa: E402

# Tokens 0, 1, 3 and Goal 4 of a graph without forms. With a form after each new word they are 0, 2, 5 and 6.
FORMS = [1, 3, 4]
BASE = {
    "answer": {"text": "a dog", "ids": [4, 6], "record": {"interventions": [{"kind": "token_set", "node": 1, "old": 4}]},
               "reads": [{"value": "7", "graph": {"goal": 3, "results": []}}]},
    "read": {"log_prob_bits": [13830554455654793216, 4], "evidence": {"tokens": [[0, 4], [1, 6]], "numeric": None}},
    "mentions": [{"node": 2, "token": 1, "is": None, "identities": {"Ok": [[3, 0.25]]}}],
}
HEAD = {
    "answer": {"text": "a dog", "ids": [4, 6], "record": {"interventions": [{"kind": "token_set", "node": 2, "old": 4}]},
               "reads": [{"value": "7", "graph": {"goal": 6, "results": []}}]},
    "read": {"log_prob_bits": [13830554455654793216, 4], "evidence": {"tokens": [[0, 4], [2, 6]], "numeric": None}},
    "mentions": [{"node": 5, "token": 2, "is": None, "identities": {"Ok": [[6, 0.25]]}}],
}


def lines(output, forms):
    return [json.dumps({"request": 0, "stage": "read", "forms": forms, "output": output})]


class Compare(unittest.TestCase):
    def head(self, change):
        x = copy.deepcopy(HEAD)
        change(x)
        return lines(x, FORMS)

    def refused(self, change, where):
        with self.assertRaisesRegex(Different, where):
            compare(lines(BASE, []), self.head(change))

    def test_moved_ids_in_listed_fields_are_identical(self):
        self.assertEqual(compare(lines(BASE, []), lines(HEAD, FORMS)), ({}, {}))

    def test_each_file_is_of_one_revision(self):
        def run(*revisions):
            return [x for r in revisions for x in lines({"record": {"engine_revision": r, "model": "m"}}, [])]

        self.assertEqual(compare(run("a", "a"), run("b", "b")), ({"revision": "a"}, {"revision": "b"}))
        with self.assertRaisesRegex(Different, "revision c in a file of b"):
            compare(run("a", "a"), run("b", "c"))

    def test_only_the_copy_read_s_version_and_new_report_are_excepted(self):
        def run(family="copy", terms=None, policy="v1", bits=4):
            d = {"family": family, "policy_id": policy, "terms": {"places": [], **(terms or {})}}
            return lines({"read": {"log_prob_bits": [bits], "evidence": {"decisions": [d]}}}, [])

        new = {"unresolved": [2]}
        compare(run(), run(terms=new, policy="v2"))
        with self.assertRaisesRegex(Different, r"log_prob_bits\[0\]"):
            compare(run(), run(terms=new, policy="v2", bits=5))
        with self.assertRaisesRegex(Different, "policy_id"):
            compare(run("exact"), run("exact", policy="v2"))
        with self.assertRaisesRegex(Different, r"terms: fields \['unresolved'\]"):
            compare(run("exact"), run("exact", terms=new))
        with self.assertRaisesRegex(Different, r"terms: fields \['other'\]"):
            compare(run(), run(terms={"other": 1}, policy="v2"))
        # both sides report: the report is compared
        with self.assertRaisesRegex(Different, r"unresolved\[0\]: 2 and 1"):
            compare(run(terms=new), run(terms={"unresolved": [1]}))
        with self.assertRaisesRegex(Different, "copy policy v3 in a file of v2"):
            compare(run() * 2, run(terms=new, policy="v2") + run(terms=new, policy="v3"))

    def test_one_log_probability_that_differs_by_a_bit_fails(self):
        self.refused(lambda x: x["read"]["log_prob_bits"].__setitem__(1, 5), r"log_prob_bits\[1\]: 4 and 5")

    def test_a_moved_id_outside_the_list_fails(self):
        base, head = copy.deepcopy(BASE), copy.deepcopy(HEAD)
        base["answer"]["reads"][0]["position"], head["answer"]["reads"][0]["position"] = 3, 6
        with self.assertRaisesRegex(Different, r"reads\[0\]\.position: 3 and 6"):
            compare(lines(base, []), lines(head, FORMS))

    def test_a_listed_field_that_names_another_node_fails(self):
        self.refused(lambda x: x["mentions"][0].update(token=0), r"mentions\[0\]\.token: 1 and 0")

    def test_a_listed_field_that_names_a_form_fails(self):
        self.refused(lambda x: x["mentions"][0].update(token=1), "node 1 is a form")

    def test_an_edited_word_is_not_a_node_id(self):
        # interventions.*.old is a word: ranking it would turn a changed word into an equal one
        self.refused(lambda x: x["answer"]["record"]["interventions"][0].update(old=7), r"\.old: 4 and 7")

    def test_text_weights_types_and_missing_fields_are_compared_as_written(self):
        self.refused(lambda x: x["answer"].update(text="a cat"), r"answer\.text")
        self.refused(lambda x: x["mentions"][0]["identities"]["Ok"][0].__setitem__(1, 0.250000001), "identities")
        self.refused(lambda x: x["answer"]["ids"].__setitem__(0, 4.0), r"ids\[0\]")
        self.refused(lambda x: x["mentions"][0].pop("is"), r"mentions\[0\]: fields \['is'\]")

    def test_a_missing_line_fails(self):
        with self.assertRaisesRegex(Different, "1 and 2 lines"):
            compare(lines(BASE, []), lines(HEAD, FORMS) * 2)


if __name__ == "__main__":
    unittest.main()
