"""Re-mark saved SVAMP outputs under contract 1.1, without touching them.

    python benchmarks/scripts/remark_svamp.py OUT.json DIR [DIR ...]

Finds every qlm_svamp.samples.jsonl below the directories, marks the stored generations with both contracts, and
checks that the 1.0 mark equals the stored one. Writes file, sha256, n, both scores and the changed items to OUT."""
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks"))
import utils  # noqa: E402  (tasks/utils.py)


def remark(path):
    rows = [json.loads(line) for line in open(path)]
    marks = [(r, utils.svamp_process(r["doc"], [r["resps"][0][0]])) for r in rows]
    n = len(rows)
    return {"file": path, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "n": n,
            "stored_marks_not_reproduced": sum(m.get("exact_match_v1_0") != float(r["exact_match"]) for r, m in marks
                                               if "exact_match_v1_0" not in r),
            "v1_0": sum(m["exact_match_v1_0"] for _, m in marks) / n if n else None,
            "v1_1": sum(m["exact_match"] for _, m in marks) / n if n else None,
            "changed": [{"doc_id": r["doc_id"], "output": r["resps"][0][0][:40], "answer": r["doc"]["Answer"],
                         "v1_0": m["exact_match_v1_0"], "v1_1": m["exact_match"]}
                        for r, m in marks if m["exact_match"] != m["exact_match_v1_0"]]}


if __name__ == "__main__":
    out, dirs = sys.argv[1], sys.argv[2:]
    files = sorted({os.path.realpath(f) for d in dirs
                    for f in glob.glob(os.path.join(d, "**", "qlm_svamp.samples.jsonl"), recursive=True)})
    res = [remark(f) for f in files]
    with open(out, "w") as f:
        json.dump({"contract": "qlm_svamp 1.1", "records": res}, f, indent=1)
    for r in res:
        print(f"{r['n']:4d}  v1.0 {100 * (r['v1_0'] or 0):6.2f}  v1.1 {100 * (r['v1_1'] or 0):6.2f}  "
              f"changed {len(r['changed'])}  not reproduced {r['stored_marks_not_reproduced']}  {r['file']}")
