"""Decision tests with the same event and API shapes as the base checker."""
import itertools
import json
import os
import unittest
from unittest.mock import patch

import review

HEAD = "a" * 40
APPROVE = f"QLM-ARCH APPROVE {HEAD}"
BLOCK = f"QLM-ARCH BLOCK {HEAD}"


IDS = itertools.count()


def comment(body, user=1):
    return {"id": next(IDS), "created_at": "2026-12-19T10:00:00Z",
            "updated_at": "2026-12-19T10:00:00Z", "body": body, "user": {"id": user}}


class Decisions(unittest.TestCase):
    def check(self, comments=(), reviews=(), author=1, kind="User"):
        event = {
            "repository": {"owner": {"id": 1, "login": "owner", "type": kind}},
            "pull_request": {"number": 5, "user": {"id": author, "login": "writer"},
                             "head": {"sha": HEAD}},
        }
        def response(args):
            url = args[-1]
            rows = comments if url.endswith("/comments") else reviews
            return json.dumps([[row] for row in rows])

        with patch.dict(os.environ, GITHUB_EVENT_PATH="event", GITHUB_REPOSITORY="owner/repo"), \
                patch.object(review.Path, "read_text", return_value=json.dumps(event)), \
                patch.object(review.subprocess, "check_output", side_effect=response):
            review.check_approval()

    def test_one_owner_decision_and_withdrawal(self):
        self.check([comment(APPROVE)])
        self.check([comment(BLOCK), comment(APPROVE)])
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE), comment(BLOCK)])

    def test_order_and_edits_across_pages(self):
        early, late = comment(APPROVE), comment(BLOCK)
        with self.assertRaises(SystemExit):
            self.check([late, early])
        later = "2026-12-19T10:00:01Z"
        self.check([dict(early, created_at=later, updated_at=later), late])
        with self.assertRaises(SystemExit):
            self.check([dict(early, updated_at=later)])
        self.check([early, dict(late, updated_at=later)])

    def test_no_implicit_or_stale_authority(self):
        for rows in [[], [comment(APPROVE, 2)], [comment(APPROVE[:-1])],
                     [comment("> " + APPROVE)], [comment(APPROVE + "\nchanges requested")],
                     [comment(APPROVE.replace(HEAD, "b" * 40))]]:
            with self.assertRaises(SystemExit):
                self.check(rows)
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE)], kind="Organization")
        with self.assertRaises(SystemExit):
            self.check([comment(APPROVE)], author=2)

    def test_formal_review_still_works(self):
        ok = dict(user={"login": "member"}, author_association="MEMBER",
                  commit_id=HEAD, body="QLM-ARCH", state="APPROVED")
        self.check(reviews=[ok], author=2)
        with self.assertRaises(SystemExit):
            self.check([comment(BLOCK)], [ok])
        with self.assertRaises(SystemExit):
            self.check(reviews=[ok, dict(ok, state="CHANGES_REQUESTED")])
        with self.assertRaises(SystemExit):
            self.check(reviews=[dict(ok, user={"login": "writer"})])


class RustOnly(unittest.TestCase):
    def test_named_rust_gates_must_run(self):
        """Simulate missing or ignored filters without starting a build."""
        import subprocess
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            cargo = Path(directory) / "cargo"
            cargo.write_text("""#!/bin/sh
case "$1" in
    tree|build) exit 0 ;;
    test) echo "$*" >> "$LOG"; cat "$RESULTS" ;;
    *) exit 1 ;;
esac
""")
            cargo.chmod(0o755)
            script = Path(__file__).with_name("rust-only.sh")
            log = cargo.with_name("calls")
            results = cargo.with_name("results")

            def run(output):
                results.write_text(output)
                log.write_text("")
                env = dict(os.environ, PATH=directory + os.pathsep + os.environ["PATH"],
                           QLM_REQUIRE_NO_PYTHON="0", LOG=str(log), RESULTS=str(results))
                return subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True)

            names = [line.split()[1] for line in script.read_text().splitlines()
                     if line.startswith("require_test ")] or ["acquires_repeated_addition"]
            passed = "".join(f"test {name} ... ok\n" for name in names)
            success = run(passed)
            self.assertEqual(success.returncode, 0, success.stderr)
            for flag in ("--lib fit::embed", "--lib fit::relevance", "--test occurrence"):
                self.assertIn(flag, log.read_text())
            for name in ("fit::embed::tests::the_embedding_is_u_root_s_and_deterministic",
                         "fit::relevance::tests::running_sums_form_the_reference_system",
                         "cold_acquisition_retains_the_active_veto_and_training_loss"):
                for status in ("running 0 tests", f"test {name} ... ignored"):
                    failed = run(passed.replace(f"test {name} ... ok", status))
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertIn(name, failed.stderr)


class Coverage(unittest.TestCase):
    def test_guard_the_integration_gates_and_cli(self):
        for path in (".cargo/config.toml", ".github/workflows/workbench.yml", "Makefile",
                     "crates/qlm-block/tests/dependence/score.rs",
                     "apps/workbench/src/main.ts", "bench/consumer/Cargo.toml",
                     "benchmarks/test.json", "research/runner.rs", "training/train.rs",
                     "tools/predict/Cargo.toml", "crates/qlm-api/src/lib.rs",
                     "outside/Cargo.toml", "outside/consumer.rs",
                     "crates/qlm-cli/tests/occurrence.rs",
                     "crates/qlm-cli/tests/common/mod.rs"):
            with self.subTest(path=path), patch.object(review, "git", side_effect=[path, "", ""]):
                self.assertTrue(review.review_required("base"))

    def test_ordinary_docs_do_not_add_an_approval(self):
        with patch.object(review, "git", side_effect=["docs/README.md", ""]):
            self.assertFalse(review.review_required("base"))

    def test_constitution_answers(self):
        from pathlib import Path
        import textwrap

        workflow = Path(__file__).resolve().parents[2] / ".github/workflows/constitution.yml"
        source = textwrap.dedent(workflow.read_text().split("run: |\n")[-1])
        template = workflow.parents[1] / "pull_request_template.md"
        headings = [line for line in template.read_text().splitlines() if line.startswith("## ")]
        self.assertEqual(len(set(headings)), 13)

        def check(paths, answer, omit=None):
            body = "\n".join(h + "\n" + ("<!-- hidden -->" if h == omit else answer) for h in headings)
            event = {"pull_request": {"body": body, "base": {"sha": "base"}}}
            with patch.dict(os.environ, GITHUB_EVENT_PATH="event"), \
                    patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(event))), \
                    patch("subprocess.check_output", return_value=paths), patch("builtins.print"), \
                    self.assertRaises(SystemExit) as result:
                exec(source, {})
            return bool(result.exception.code)

        docs = "docs/architecture/guide.md\0crates/qlm-block/tests/test.rs\0"
        mixed = docs + "crates/qlm-block/src/lib.rs\0"
        for heading in headings:
            with self.subTest(heading=heading):
                self.assertTrue(check(mixed, "Evidence attached.", omit=heading))
        self.assertFalse(check(docs, "N/A"))
        self.assertTrue(check(docs, "<!-- hidden -->"))
        self.assertTrue(check(mixed, "n/a"))
        self.assertTrue(check(mixed, "**N/A**."))
        self.assertTrue(check(mixed, "Not applicable"))
        self.assertFalse(check(mixed, "Tested against the base in fixture X."))


class ConsumerBoundary(unittest.TestCase):
    def test_manifest_scope(self):
        from public_api import consumers
        paths = ["Cargo.toml", "crates/qlm-block/Cargo.toml", "research/test.rs",
                 "bench/demo/Cargo.toml", "crates/qlm-api/examples/consumer/Cargo.toml"]
        self.assertEqual([str(p) for p in consumers(paths)], paths[-2:])

    def test_external_workspace_inherited_alias_and_target(self):
        from public_api import check
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "app").mkdir()
            (root / "app/lib.rs").touch()
            manifest = root / "Cargo.toml"
            manifest.write_text('[workspace]\nmembers=["app"]\nresolver="2"\n'
                                '[workspace.dependencies]\nx={package="qlm-block",version="1"}\n')
            app = root / "app/Cargo.toml"
            body = ('[package]\nname="consumer"\nversion="0.1.0"\nedition="2021"\n'
                    '[lib]\npath="lib.rs"\n[dependencies]\nqlm-api="1"\nserde_json="1"\n')
            app.write_text(body)
            self.assertEqual(check(app), [])
            app.write_text(body + 'x.workspace=true\n[dev-dependencies]\nknotrail="1"\n'
                           '[target.\'cfg(windows)\'.build-dependencies]\n'
                           'hidden={package="qlm-program",version="1"}\n')
            for path in [app, manifest]:
                errors = check(path)
                self.assertEqual(len(errors), 3)
                for name in ("qlm-block", "knotrail", "qlm-program"):
                    self.assertTrue(any(name in error for error in errors))
            (root / "lib.rs").touch()
            manifest.write_text(manifest.read_text() + body.replace("consumer", "parent"))
            self.assertEqual(len(check(manifest)), 3)
