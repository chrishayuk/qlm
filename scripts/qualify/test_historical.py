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

    def test_qualification_uses_its_own_rust_outputs_only(self):
        import os
        import tempfile
        import json

        overrides = {k: "/unrelated" for k in ("QLM_SLOT_CHECKPOINTS", "QLM_SPELL_CHECKPOINT",
                                                "SECTION_FIXTURES", "SECTIONS_OUT")}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, overrides), \
                patch.object(runner, "NR7_NATIVE", str(Path(d) / "native")), \
                patch.object(runner, "check", return_value={"status": "pass"}) as writer:
            folder = Path(d) / "section-parity"
            self.assertIn("invalid section manifest", runner.historical_sections(d)[1])
            for name, expected in runner.SECTION_IDS.items():
                (folder / name).mkdir(parents=True)
                (folder / name / "manifest.json").write_text(json.dumps({"checkpoint_id": expected}))
            extra, error = runner.historical_sections(d)
            self.assertIsNone(error)
            self.assertIn(str(Path(d) / "native"), writer.call_args.args[2])
            self.assertIn(str(folder), writer.call_args.args[2])
            for target in ("parity-arch", "parity-sections"):
                commands = runner.make_commands(target, extra)
                self.assertNotIn("/unrelated", "\n".join(commands))
                for command in commands:
                    if set(runner.suites_of(command)).intersection(runner.HISTORICAL):
                        self.assertIn(str(folder), command)
            writer.return_value = {"status": "fail"}
            self.assertIn("did not succeed", runner.historical_sections(d)[1])
            writer.return_value = {"status": "pass"}
            for name, expected in runner.SECTION_IDS.items():
                path = folder / name / "manifest.json"
                path.write_text('{"checkpoint_id":"other"}')
                self.assertIn(name, runner.historical_sections(d)[1])
                path.write_text(json.dumps({"checkpoint_id": expected}))

    def test_failed_writer_blocks_all_and_only_the_historical_suites(self):
        commands = ["python python/tests/" + s for s in (*runner.HISTORICAL, "test_exact_memory.py")]
        with patch.object(runner, "PARITY_TARGETS", ["parity-arch"]), \
                patch.object(runner, "nr7_fixtures", return_value="/work/verified"), \
                patch.object(runner, "historical_sections", return_value=([], "bad writer")), \
                patch.object(runner, "make_commands", return_value=commands), \
                patch.object(runner.glob, "glob", return_value=[]), patch.object(runner, "check") as check:
            runner.g_parity_and_suites(True)
            reasons = {call.args[2]: call.kwargs["after_fail"] for call in check.call_args_list}
            self.assertEqual(reasons, {c: None if c == commands[-1] else "bad writer" for c in commands})
