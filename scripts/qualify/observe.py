"""Process-isolated observer measurements. Supply executable and a fresh output folder."""
import json
import os
import random
import resource
import statistics
import subprocess
import sys
from pathlib import Path

exe, models, root = sys.argv[1:]
root = Path(root)
root.mkdir(mode=0o700)
levels = ["NONE", "OFF", "SUMMARY", "PROFILE", "TRACE", "RESEARCH"]
rows = []
rng = random.Random(133)
for size in (100, 1000, 10000):
    db = Path(models)/f"model{size}.db"
    digest = None
    for batch in range(3):
        for level in rng.sample(levels, len(levels)):
            key = f"{size}-{level}-{batch}"
            dest = root/(key+".jsonl")
            with (root/(key+".json")).open("xb") as stream:
                proc = subprocess.Popen(["perl", "-e", "alarm 90;exec @ARGV", exe, level, db, dest, "128"], stdout=stream)
                _, code, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(code)
                if proc.returncode:
                    raise RuntimeError(key)
            v = json.loads((root/(key+".json")).read_bytes())
            if digest is None:
                digest = v["result_digest"]
            if v["result_digest"] != digest or dest.stat().st_size != v["bytes"]:
                raise ValueError(key)
            rows.append(dict(v, peak_bytes=usage.ru_maxrss*(1 if sys.platform=="darwin" else 1024),
                             stories=size, round=batch, per_second=v["n"]*1e9/v["warm_ns"]))
            (root/"runs.json").write_text(json.dumps(rows, indent=2)+"\n")
    for level in levels:
        sample = [s for s in rows if s["stories"] == size and s["level"] == level]
        print(size, level, *[round(statistics.median(s[k] for s in sample), 2)
                            for k in ("per_second","p50_ns","p95_ns","p99_ns","peak_bytes","events","bytes","write_ns")], flush=True)
