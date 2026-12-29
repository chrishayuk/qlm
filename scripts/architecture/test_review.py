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
                     "docs/architecture/engine-requirements.md",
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

    def test_wrapper_and_alternate_path_to_same_internal_package(self):
        from pathlib import Path
        import subprocess
        from tempfile import TemporaryDirectory
        import public_api

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()

            def package(name, dependencies=""):
                directory = root / name
                directory.mkdir(exist_ok=True)
                (directory / "lib.rs").touch()
                manifest = directory / "Cargo.toml"
                manifest.write_text(f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2021"\n'
                                    '[lib]\npath="lib.rs"\n' + dependencies)
                return manifest

            def locked(path):
                subprocess.run(["cargo", "generate-lockfile", "--offline", "--manifest-path", str(path)],
                               check=True, capture_output=True, timeout=15)
                return public_api.check(path)

            package("qlm-block")
            package("qlm-program")
            package("knotrail")
            facade = package("qlm-api", '[dependencies]\nqlm-block={path="../qlm-block"}\n')
            package("bridge", '[dependencies]\nqlm-api={path="../qlm-api"}\n')
            package("helper", '[dependencies]\nbridge={path="../bridge"}\n')
            app = package("consumer", '[dependencies]\nhelper={path="../helper"}\n')
            # External wrapper and implementation packages are separate workspaces.
            self.assertIn("helper -> bridge -> qlm-api", locked(app)[0])
            with patch.object(public_api, "FACADE", facade):
                self.assertEqual(locked(app), [])
                package("bridge", '[dependencies]\nqlm-api={path="../qlm-api"}\n'
                        'other={package="qlm-block",path="../qlm-block"}\n'
                        '[target.\'cfg(windows)\'.build-dependencies]\n'
                        'hidden={package="qlm-program",path="../qlm-program"}\n')
                errors = locked(app)
                self.assertEqual(len(errors), 2)
                for name in ("qlm-block", "qlm-program"):
                    self.assertTrue(any("consumer -> helper -> bridge -> " + name in e for e in errors))
                # A separate consumer workspace inherits a renamed dev dependency.
                workspace = root / "Cargo.toml"
                workspace.write_text('[workspace]\nmembers=["consumer"]\nresolver="2"\n'
                                     'exclude=["qlm-api","qlm-program","helper","bridge","knotrail","qlm-block"]\n'
                                     '[workspace.dependencies]\nx={package="knotrail",path="knotrail"}\n')
                package("consumer", '[dev-dependencies]\nx.workspace=true\n')
                for manifest in (app, workspace):
                    self.assertIn("consumer -> knotrail", locked(manifest)[0])

    def test_unresolved_graph_is_not_a_pass(self):
        import public_api
        import subprocess
        with patch.object(public_api.subprocess, "check_output",
                          side_effect=subprocess.CalledProcessError(101, "cargo")):
            with self.assertRaises(subprocess.CalledProcessError):
                public_api.check(public_api.ROOT / "Cargo.toml")


class AuthorityBoundary(unittest.TestCase):
    def test_final_response_and_dependency_parity(self):
        from copy import deepcopy
        from check_replay import compare

        header = dict(engine_revision="base", checkpoint_id="model")
        request = dict(max_tokens=1, distribution=True)
        row = dict(ids=[0], distribution=dict(log_probs=[-0.5, -1.2, -2.4],
                                               replay_equal=True, evidence=dict(source=1)))
        def check(final, response=row):
            compare([request], [final], [header, response], "base", "model")

        settings = dict(max_tokens=1, close=False, derivations=False, ends=1, sample=None)
        check(dict(row, settings=settings))
        with self.assertRaises(ValueError):
            check(dict(row, settings=dict(settings, external_weights=[1, 2])))
        for key in ("distribution", "source", "ids", "replay", "edits"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                modified = deepcopy(row)
                if key == "distribution":
                    modified["distribution"]["log_probs"][1:] = [-2.4, -1.2]
                elif key == "source":
                    modified["distribution"]["evidence"]["source"] = 3
                elif key == "ids":
                    modified["ids"] = [1]
                elif key == "replay":
                    modified["distribution"]["replay_equal"] = False
                else:
                    modified["interventions"] = [row["distribution"]]
                check(modified, modified if key in ("replay", "edits") else row)
        for requests, revision, checkpoint in (([], "base", "model"),
                                                ([request], "other", "model"),
                                                ([request], "base", "other")):
            with self.assertRaises(ValueError):
                compare(requests, [row], [header, row], revision, checkpoint)


class AcceptanceFixtures(unittest.TestCase):
    def test_matched_populations_and_no_overwrite(self):
        from collections import Counter
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from occurrence_control import export_fixtures

        with TemporaryDirectory() as tmp:
            panel = Path(tmp) / "panel"
            export_fixtures(panel)
            with self.assertRaises(FileExistsError):
                export_fixtures(panel)
            for n in range(5):
                lines = (panel / f"observations-{n}.txt").read_text().splitlines()
                self.assertEqual(len(lines), 80)
                counts = Counter(" ".join(lines).split())
                prefixes = Counter(line.rsplit(" ", 1)[0] for line in lines)
                if n == 0:
                    reference = counts, prefixes
                self.assertEqual((counts, prefixes), reference)
                for prefix, total in prefixes.items():
                    first = prefix.split()[1]
                    self.assertEqual(4 * lines.count(prefix + " " + first), n * total)
            probes = [json.loads(line) for line in (panel / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(set(r["prompt"] for r in probes)), 20)
            for r in probes:
                self.assertTrue(r["distribution"])
                self.assertTrue(set(r["prompt"].split()[1:3]).isdisjoint(counts))
