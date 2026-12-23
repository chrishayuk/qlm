"""Historical qualification needs all fixtures and actual suite results."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("qualification", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Historical(unittest.TestCase):
    def test_missing_and_failed_prerequisites(self):
        with patch.object(runner, "RECORDS", []):
            for suite in runner.HISTORICAL:
                name = "parity-arch: " + suite
                for inputs in (dict(needs=[(__file__, "manifest.json")]), dict(after_fail="writer failed")):
                    record = runner.check(name, "parity", "never run", **inputs)
                    self.assertEqual(record["status"], "fail")
                    self.assertTrue(runner.REQUIRED[suite][1](record))
            other = runner.check("optional", "parity", "never run", after_fail="missing")
            self.assertEqual(other["status"], "skip")
