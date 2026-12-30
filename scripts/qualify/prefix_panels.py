"""Verify exact, caller-supplied Wave 2 inputs against public CLI reports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("worker", type=Path)
p.add_argument("items", type=Path)
p.add_argument("output", type=Path)
p.add_argument("models", nargs="+")
args = p.parse_args()
args.output.mkdir(mode=0o700)
catalogue = json.loads(subprocess.check_output([args.worker,"catalogue"],timeout=30))
bounds = "--max-stories 10000 --max-tokens 3000000 --max-steps 32 --max-evidence 32".split()


def cli(op, model, *extra, refuse=False):
    proc = subprocess.run([args.worker,op,model,*extra,*bounds],timeout=420,capture_output=True)
    if refuse:
        if not proc.returncode or b"fixture mismatch" not in proc.stderr:
            raise ValueError("altered fixture was not explicitly rejected")
        return
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode())
    return json.loads(proc.stdout)["result"]


def paired(model, params):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"params.json"
        path.write_text(json.dumps(params))
        return cli("call",model,"--method","benchmark.compare","--params",path)


prior, summaries = {}, []
for source in args.models:
    info = cli("info",source)
    pin = info["pin"]
    model = source if source.endswith("@"+pin) else source+"@"+pin
    for spec in catalogue["entries"]:
        if not spec["executable"] or spec.get("input") != "pinned_jsonl":
            continue
        suite = spec["id"]
        path = args.items/spec["file"]
        raw = path.read_bytes()
        flags = ["--suite",suite,"--input",path]
        report = cli("evaluate",model,*flags)
        if report["pin"] != pin or report["fixture_sha256"] != spec["fixture_sha256"]:
            raise ValueError("revision or fixture mismatch")
        rows = report["cases"]
        if len(rows) != spec["count"] or len(set(r["id"] for r in rows)) != len(rows):
            raise ValueError("incomplete or duplicate cases")
        for row in (rows[0],rows[-1]):
            case = cli("evaluate",model,*flags,"--case-id",row["id"])
            replay = cli("run",model,"--prompt",row["prompt"],"--steps",str(spec["steps"]),"--limit","0")
            if (case["cases"] != [row] or replay["row_pin"] != row["row_pin"]
                    or replay["continuation"] != row["actual"]):
                raise ValueError("case cannot be replayed")
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder)/"altered.jsonl"
            altered.write_bytes(raw+b"\n")
            cli("evaluate",model,"--suite",suite,"--input",altered,refuse=True)
        target = args.output/(pin+"-"+suite+".json")
        target.write_text(json.dumps(report, ensure_ascii=False))
        summary = dict(stories=info["stories"],pin=pin,protocol=suite,report=report["report_sha256"],
                       fixture=report["fixture_sha256"],counts=report["summary"],
                       reasons=dict(Counter(row["reason"] for row in rows)))
        if suite in prior:
            diff = paired(model, dict(left=prior[suite],right=report,fixture=raw.decode()))
            if diff != paired(model, dict(left=prior[suite],right=report)):
                raise ValueError("offline comparison changed the result")
            summary["pair"] = {k:v for k,v in diff.items() if k!="cases"}
        prior[suite]=report
        summaries.append(summary)
        print(info["stories"],suite,summary["reasons"],flush=True)
if len(summaries)!=5*len(args.models):
    raise ValueError("expected five external panels per model")
(args.output/"summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
