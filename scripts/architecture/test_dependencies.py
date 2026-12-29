import unittest

import dependencies as audit


class DependencyLog(unittest.TestCase):
    def setUp(self):
        self.text = audit.REGISTER.read_text()
        self.expected = audit.records(self.text)
        self.rows = [s for s in self.text.splitlines() if s.startswith("DEPENDENCY")]

    def test_population(self):
        self.assertEqual(len(self.expected), 194)
        self.assertEqual(len(audit.IDS), 37)
        with self.assertRaises(ValueError):
            audit.checked(self.text)
        with self.assertRaises(ValueError):
            audit.checked(self.text + "test result: ok.\n" * audit.BINARIES + "test result: FAILED")

    def test_missing_duplicate_and_changed_evidence(self):
        for text in [
            self.text + self.rows[0],
            self.text.replace(self.rows[0], ""),
            self.text.replace("B1.2\t", "B1.7\t"),
            self.text.replace(self.rows[0][-64:], "0" * 64),
            self.text.replace("\tboth\t", "\tsame\t", 1),
        ]:
            with self.assertRaises(ValueError):
                audit.compare(audit.records(text), self.expected)

    def test_index_reconciles_only_the_two_work_counts(self):
        expected, changed = audit.indexed_expectations(self.expected)
        self.assertEqual(changed, ["resume.held", "resume.reads"])
        self.assertEqual(audit.indexed_expectations(expected), (expected, []))
        self.assertEqual(sum(self.expected[k] != v for k, v in expected.items()), 2)
        with self.assertRaises(ValueError):
            audit.compare(self.expected, expected)
        for field in changed:
            key = "B1.2", field
            self.assertEqual(self.expected[key][-1], audit.wake_digest(5, 2))
            self.assertEqual(expected[key][:-1], self.expected[key][:-1])
            for i, value in enumerate(["same", "both", "same", audit.wake_digest(4, 1)]):
                row = expected[key].copy()
                row[i] = value
                with self.assertRaises(ValueError):
                    audit.compare({**expected, key: row}, expected)
