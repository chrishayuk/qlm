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

    def test_requires_complete_output_even_on_successful_exit(self):
        with patch.multiple(runner, RECORDS=[], RAN={}, LOGS="."), patch.object(runner, "sh") as shell:
            for output, expected in [
                ("ok one check\n", "fail"),
                ("SKIP held-out\nPASS 0 failures\n", "fail"),
                ("PASS 0 failures\n", "pass"),
                ("ok one check\nall checks passed\n", "pass"),
            ]:
                shell.return_value = (0, output, 0.0)
                record = runner.check("parity-arch: test_compute.py", "parity", output,
                                      parse=runner.parse_suite)
                self.assertEqual(record["status"], expected)
