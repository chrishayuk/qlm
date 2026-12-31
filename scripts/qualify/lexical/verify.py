"""Recount the Rust evidence and compare two supplied default CLI lifecycles."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

def recount(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 192:
        raise ValueError("expected 192 control fits")
    results = {}
    for arm in ("uniform", "zipf", "cycle"):
        subset = [r for r in rows if r["kind"] == arm]
        if [r["seed"] for r in subset] != list(range(1, 65)):
            raise ValueError("seed coverage")
        for r in subset:
            if (len(r["recorded"]) != 16 or len(r["qualified"]) != 16
                    or any(not 0 <= q <= n for q,n in zip(r["qualified"],r["recorded"]))
                    or r["recorded"][0] != 8 or r["a"] != (r["enabled_vs_withdrawn"] is not None)):
                raise ValueError("invalid key or intervention count")
        paired = [r["enabled_vs_withdrawn"] for r in subset if r["a"]]
        if any(p["bytes"] != 2560 or p["improved"]+p["degraded"]+p["equal"] != 20 for p in paired):
            raise ValueError("incomplete intervention")
        deltas = [p["before_bits"] - p["after_bits"] for p in paired]
        results[arm] = dict(any_kept=sum(any(r["qualified"]) for r in subset),
          kept=sum(sum(r["qualified"]) for r in subset), recorded=sum(sum(r["recorded"]) for r in subset),
          a=len(paired), a_helped=sum(x>0 for x in deltas), a_hurt=sum(x<0 for x in deltas),
          saved_bits=sum(deltas), tested_bytes=sum(p["bytes"] for p in paired))
    return results

def lifecycle(worker):
    result = subprocess.check_output(["bash","scripts/smoke.sh",worker], text=True,timeout=90)
    root = Path(result.strip().split("Verified cold lifecycle in ")[1])
    return {name:json.loads((root/name).read_bytes())["result"]
            for name in ("train","predict","generate","held","append","child","reopen")}

if __name__ == "__main__":
    if len(sys.argv)==3:
        before,after=map(lifecycle,sys.argv[1:])
        if before != after:
            raise ValueError("default result drift")
        result={k:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
                for k,v in before.items()}
    else:
        result=recount(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("controls.jsonl"))
    print(json.dumps(result,indent=2,sort_keys=True))
