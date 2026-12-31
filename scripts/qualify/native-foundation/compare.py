"""Fresh CLI processes and public fixtures only. Run from the checkout root."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

limits = "--max-stories 10000 --max-tokens 3000000 --max-steps 32 --max-evidence 32".split()
lesson = Path("examples/data/lesson.txt").read_text()
assert len(lesson.splitlines()) == 100


def check(binary, n, folder):
    root = Path(folder)
    source = root / "train.txt"
    source.write_text(lesson * (n // 100))
    db = str(root / "graph.db")
    record = {}
    results = {}

    def run(label, command, pin, *args):
        name = db if not pin else db + "@" + pin
        with tempfile.TemporaryFile() as f:
            start = time.monotonic_ns()
            child = subprocess.Popen([binary, command, name, *args, *limits], stdout=f)
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = time.monotonic_ns() - start
            child.returncode = os.waitstatus_to_exitcode(status)
            assert child.returncode == 0, label
            f.seek(0)
            row = json.load(f)["result"]
        revision = row.pop("pin")
        if command in ("authority", "append"):
            assert row.pop("parent") == pin and revision != pin
        if command not in ("authority", "append", "fit"):
            assert revision == pin
        # The report digest includes the revision. Compare its entire result payload separately.
        row.pop("report_sha256", None)
        results[label] = row
        record[label] = {
            "ms": elapsed / 1e6, "pin": revision,
            "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            "sha256": hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
        }
        return revision

    parent = run("fit", "fit", None, "--input", str(source))
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and p != source)
    run("open", "info", parent)
    for stage in ("before", "off", "restore", "append", "history"):
        if stage == "before" or stage == "history":
            pin = parent
        elif stage == "append":
            pin = run(stage, "append", pin, "--input", "examples/data/append.txt")
        else:
            pin = run(stage, "authority", pin, "--enabled", "false" if stage == "off" else "true")
        run(stage + "_predict", "run", pin, "--prompt", "Jo has a", "--steps", "0", "--limit", "32")
        run(stage + "_greedy", "run", pin, "--prompt", "Jo has a", "--steps", "6")
        run(stage + "_sample", "run", pin, "--prompt", "Ada has", "--steps", "8", "--seed", "7")
        run(stage + "_held", "evaluate", pin, "--input", "examples/data/held.txt")
    for suffix in ("predict", "greedy", "sample", "held"):
        assert results["before_"+suffix] == results["history_"+suffix] == results["restore_"+suffix]
    return dict(n=n, storage=size, targets=results["before_held"]["targets"], phases=record), results


out = []
for n in (100, 1000, 9000):
    for trial in range(3):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            base, old = check(sys.argv[1], n, a)
            native, new = check(sys.argv[2], n, b)
            assert old == new, [key for key in old if old[key] != new[key]]
            assert base["phases"]["fit"]["pin"] != native["phases"]["fit"]["pin"]
            print(n, trial, base["storage"], native["storage"], base["targets"], flush=True)
            out.append(dict(trial=trial, base=base, native=native))
            Path(sys.argv[3]).write_text(json.dumps(out, indent=2)+"\n")
