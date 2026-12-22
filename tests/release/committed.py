"""Append a diagnostic to a disposable Git archive. Never modifies the checkout."""

import argparse
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("tree")
args = parser.parse_args()
root = args.directory.resolve()
tree = args.tree
env = os.environ.copy()
env.pop("QLM_TEST_ORDINARY_USE_INPUT", None)
env["CARGO_TARGET_DIR"] = str(root / "target")
if root.exists() or len(tree) != 40:
    raise ValueError("expected new directory and full Git tree id")
if subprocess.check_output(["git", "cat-file", "-t", tree]).strip() != b"tree":
    raise ValueError("expected tree")
root.mkdir()
with subprocess.Popen(["git", "archive", tree], stdout=subprocess.PIPE) as archive:
    subprocess.run(["tar", "-xf", "-", "-C", root], stdin=archive.stdout, check=True)
    if archive.wait():
        raise RuntimeError("incomplete archive")
print("Source tree before test instrumentation", tree, flush=True)


def check(suite, case):
    run = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "-p",
            "qlm-block",
            "--test",
            suite,
            case,
            "--",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ],
        cwd=root,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        timeout=1200,
    )
    print(run.stdout, flush=True)
    run.check_returncode()
    if "test result: ok. 1 passed; 0 failed; 0 ignored;" not in run.stdout or (
        f"test {case} ..." not in run.stdout
    ):
        raise RuntimeError(f"missing, skipped or repeated case {case}")
    return run.stdout


# The ordinary logged transport and its subprocess controls run on the
# unmodified tree. Keep the supplied commitment fixture separate.
for name in (
    "ordinary_result_use_reconstructs_from_the_session_log",
    "a_mention_edit_under_a_committed_result_is_refused_with_nothing_changed",
    "committed_reference_uses_protect_the_numeric_mention",
):
    check("compose_numeric", f"graph_edit::{name}")
check(
    "compose_sections",
    "slot_identity_sets::committed_reference_uses_protect_the_slot_mention",
)

for name in (
    "each_consumer_role_keeps_its_revision_and_shared_results_remain_eligible",
    "reference_ambiguity_and_unpinned_literals_do_not_create_uses",
    "reference_pin_and_dependency_exhaustion_are_atomic",
):
    check("invoke", name)

check(
    "compose_sections",
    "slot_identity_sets::immediate_and_resumed_bindings_pin_the_same_roles_and_change_the_read",
)
invoke = root / "crates/qlm-block/tests/invoke.rs"
invoke.write_text(
    invoke.read_text() + "\n" + Path(__file__).with_name("direction.rs").read_text()
)
check("invoke", "delivery_pinned_double")

quantity = root / "crates/qlm-block/tests/cases/graph_edit.rs"
quantity.write_text(
    quantity.read_text() + "\n" + Path(__file__).with_name("repoint.rs").read_text()
)
out = check("compose_numeric", "graph_edit::delivery_committed_repoint")
if out.count("REPOINT protected=") != 9:
    raise RuntimeError("missing or repeated repoint cases")
