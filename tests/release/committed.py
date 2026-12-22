"""Append a diagnostic to a disposable Git archive. Never modifies the checkout."""

from pathlib import Path
import subprocess
import re
import sys

root = Path(sys.argv[1]).resolve()
tree = sys.argv[2]
if root.exists() or len(tree) != 40:
    raise ValueError("expected new directory and full Git tree id")
if subprocess.check_output(["git", "cat-file", "-t", tree]).strip() != b"tree":
    raise ValueError("expected tree")
root.mkdir()
with subprocess.Popen(["git", "archive", tree], stdout=subprocess.PIPE) as archive:
    subprocess.run(["tar", "-xf", "-", "-C", root], stdin=archive.stdout, check=True)
    if archive.wait():
        raise RuntimeError("incomplete archive")
test = root / "crates/qlm-block/tests/invoke.rs"
src = test.read_text()
marker = "    let first = uses.map(|r| run(&mut g, r));"
if src.count(marker) != 1:
    raise ValueError("review the changed reference fixture")
fragment = Path(__file__).with_suffix(".rs").read_text()
test.write_text(src.replace(marker, marker + "\n" + fragment))
quantity = root / "crates/qlm-block/tests/cases/graph_edit.rs"
quantity.write_text(
    quantity.read_text() + "\n" + Path(__file__).with_name("repoint.rs").read_text()
)
print("Source tree before test instrumentation", tree, flush=True)
for suite, case, expected in [
    ("invoke", "reference_", 3),
    ("compose_sections", "slot_identity_sets", 15),
    ("region", "revisions_are_local", 1),
    ("compose_numeric", "delivery_committed_repoint", 1),
]:
    package = "qlm-wgraph" if suite == "region" else "qlm-block"
    run = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "-p",
            package,
            "--test",
            suite,
            case,
            "--",
            "--nocapture",
            "--test-threads=1",
        ],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=1200,
    )
    print(run.stdout, flush=True)
    required = {
        "invoke": "reference_handoff_keeps_equal_occurrences_separate_through_an_acquired_consumer",
        "compose_sections": "late_bindings_check_only_incident_requests_and_execute_once_in_every_order",
        "region": "revisions_are_local_to_a_field_and_survive_region_compaction",
        "compose_numeric": "delivery_committed_repoint",
    }[suite]
    count = re.search(r"test result: ok\. (\d+) passed;", run.stdout)
    if not count or int(count[1]) < expected or required not in run.stdout:
        raise RuntimeError(f"review test inventory for {suite}")
