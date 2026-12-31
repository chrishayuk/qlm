"""Verify the matched 100k comparison and the ten-story growing append."""
from pathlib import Path
import json
import sys

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("assertions required")


def read(file):
    fit, edit, cold = map(json.loads, file.read_text().splitlines())
    assert [fit["phase"], edit["phase"], cold["phase"]] == ["fit", "edit", "verify-edit"]
    assert fit["n"] == edit["n"] == cold["n"] == 100000
    assert fit["pin"] == edit["pin"] != edit["withdrawal"] == cold["verified"]
    assert 0 < fit["db_bytes"] < edit["db_bytes"] == cold["db_bytes"]
    assert min(p["peak_bytes"] for p in [fit, edit, cold]) > 0
    return edit


files = [Path(s) for s in sys.argv[1:]] or [here / f"{name}-100k.jsonl" for name in ("packed", "bulk")]
packed, bulk = map(read, files)
assert packed["pin"] != bulk["pin"]
assert packed["inventory"] == bulk["inventory"] == [20178300, 919932]
assert packed["rows"] == bulk["rows"] == "0389eb85cea39b6f1e642fb09f252328af5859243ec211204d07965e709edc6f"
growth = json.loads((here / "growth.json").read_text())
assert growth["9b8d7081"]["probe_sha256"] == growth["91320a03"]["probe_sha256"]
print("Matched inventories, probability receipts, cold child pins and growing-append probes")
