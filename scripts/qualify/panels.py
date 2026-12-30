"""Replay the pinned TinyStories experiment in a fresh repository and check both interfaces."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root, output = map(Path, sys.argv[1:])
output.mkdir(exist_ok=False)
db = output / "model.db"
gold = json.loads(Path("docs/archive/qualification.json").read_text())
for file, digest in gold["populations"].items():
    if hashlib.sha256((root / file).read_bytes()).hexdigest() != digest:
        sys.exit(f"population mismatch in {file}")

def compare(actual, expected, stage):
    if actual != expected:
        sys.exit(f"{stage} differs from the recorded qualification. See {output}.")

for phase in ("train", "continue", "check"):
    log = output / (phase + ".log")
    with log.open("xb") as f:
        subprocess.run(["target/release/examples/qualify", root, db, phase],
                       check=True, timeout=1200, stdout=f)
    lines = log.read_text().splitlines()
    if phase == "check":
        compare(lines.pop().split(), gold["intervention"], "revision chain")
        expected = gold["scores"]
    else:
        expected = gold["fits"][:1] if phase == "train" else gold["fits"][1:]
    compare(list(map(json.loads, lines)), expected, phase)

for panel, expected in zip(("held", "confirm"), gold["scores"], strict=True):
    log = output / (panel + ".json")
    with log.open("xb") as f:
        subprocess.run(["target/release/qlm", "evaluate", f"{db}@{expected['pin']}",
                        "--input", root / panel, "--format", "nul", "--max-stories", "10000",
                        "--max-tokens", "3000000", "--max-steps", "32", "--max-evidence", "32"],
                       check=True, timeout=1200, stdout=f)
    scored = json.loads(log.read_bytes())["result"]
    compare({k: scored[k] for k in expected}, expected, panel)
    compare(scored["engine"], gold["fits"][-1]["engine"], "engine")
    compare(sum(map(len, scored["positions"])), expected["targets"], "position count")
    print(panel, scored["targets"], scored["perplexity"], scored["pin"])
