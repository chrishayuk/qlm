import unittest

import dependencies as audit


class DependencyLog(unittest.TestCase):
    def setUp(self):
        self.text = audit.REGISTER.read_text()
        self.expected = audit.records(self.text)
        self.rows = [s for s in self.text.splitlines() if s.startswith("DEPENDENCY")]

    def test_population(self):
        self.assertEqual(len(self.expected), 210)
        self.assertEqual(len(audit.IDS), 39)
        with self.assertRaises(ValueError):
            audit.checked(self.text)
        with self.assertRaises(ValueError):
            audit.checked(self.text + "test result: ok.\n" * 12 + "test result: FAILED")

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
