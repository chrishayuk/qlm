#!/usr/bin/env python3
"""Adapter: a native qlm trace (python/bin/qlm_trace.py's JSON) to the shared presentation
vocabulary of the explainer series (address, read, write, decode as JSON lines; see
transformer-series/research/shared/computation-trace-vocabulary.md).

Presentation only: it loses nothing from the native record, which stays the source of truth.
The native trace's own fields (scores, lifts, strength, revised nodes) are carried along.

    python3 qlm_trace_vocab.py TRACE.json [OUT.jsonl]
"""
import json, sys

src = sys.argv[1]
doc = json.load(open(src))
run = f"qlm@{doc['engine_revision'][:12]}"
lines = []
for c in doc["configs"]:
    t, op = c["trace"], c["op"]
    by = f"{op['q']}:{op['k']}:{op['v']}"
    pos = t["query_node"]
    lines.append({"engine": "qlm", "run": run, "position": pos, "op": "address", "by": by,
                  "query": {"token": t["query_token"]},
                  "matches": [{"position": m["node"], "token": m["token"], "weight": m["score"], "lift": m["lift"]} for m in t["matches"]],
                  "native": {"total": t["total"], "strength": t["strength"]}})
    lines.append({"engine": "qlm", "run": run, "position": pos, "op": "read", "by": by, "value_type": op["v"],
                  "from": [{"position": r["from_node"], "token": r["from_token"], "value": r["value"], "weight": r["weight"]} for r in t["read"]]})
    lines.append({"engine": "qlm", "run": run, "position": pos, "op": "write", "by": by, "feature": t["written_type"],
                  "values": t["written"], "native": {"revised_positions": t["revised_nodes"]}})
    for name, d in c["decoders"].items():
        lines.append({"engine": "qlm", "run": run, "position": pos, "op": "decode", "by": f"{by}/{name}",
                      "top": d["top"], "native": {"meaning": d["meaning"], "rest": d["rest"]}})
out = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + ".vocab.jsonl"
with open(out, "w") as f:
    for l in lines:
        f.write(json.dumps(l, sort_keys=True) + "\n")
print(f"wrote {out} ({len(lines)} events)")
