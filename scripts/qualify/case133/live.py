"""Run case 133 through public CLI. Operates on a fresh private copy including companion packs."""
from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or len(sys.argv) != 5:
    sys.exit("usage: python3 -B live.py QLM CLOSED_DB PARENT_PIN HELD")
binary, db, pin, panel = sys.argv[1:]
db = Path(db)
identity = json.loads(Path(__file__).with_name("identity.json").read_bytes())
raw = Path(panel).read_bytes()
assert hashlib.sha256(raw).hexdigest() == identity["population_sha256"]
prompt = raw.split(b"\0")[33][:identity["context_bytes"]]
assert hashlib.sha256(prompt).hexdigest() == identity["context_sha256"]
limits = "--max-tokens 3000000 --max-stories 10000 --max-steps 32 --max-evidence 2048".split()


def invoke(action, parent, *args):
    return json.loads(subprocess.check_output(
        [binary, action, f"{copy}@{parent}", *args, *limits], timeout=90))


def observe(parent, label):
    settings = dict(experiment="case133", request=label, level="RESEARCH", max_events=4096,
                    max_bytes=4194304, every=1)
    response = invoke("run", parent, "--prompt", prompt.decode(), "--steps", "0",
                      "--capture", json.dumps(settings))
    row = response["result"]
    evidence = row["evidence"]
    assert row["pin"] == parent and row["forms"][177] == "of" and row["ranked"][0] == 177
    assert evidence["total"] == evidence["matched"] == len(evidence["items"])
    assert evidence["matched"] == evidence["admitted"] and evidence["excluded"] == 0
    assert all(w["admitted"] for w in evidence["items"])
    assert not response["telemetry"]["truncated"]
    verify = dict(telemetry=response["telemetry"], input=dict(prompt=prompt.decode(),
                  steps=0, seed=None, evidence_offset=0, evidence_limit=2048))
    params = copy.parent/"verify.json"
    params.write_text(json.dumps(verify))
    assert invoke("call",parent,"--method","observation.verify","--params",params)["result"]["verified"]
    return row


def parent_equal_or_reproduced(reference, observed):
    if reference["parent"] == observed["parent"]:
        return reference == observed
    pins = ("parent","disabled","restored")
    def semantics(report):
        return {k: v for k,v in report.items() if k not in pins}
    return semantics(reference) == semantics(observed)


with tempfile.TemporaryDirectory() as scratch:
    copy = Path(scratch)/"case.db"
    if not db.is_file() or any(Path(str(db)+s).exists() for s in ("-wal","-shm","-journal")):
        raise ValueError("supply a closed, checkpointed database")
    shutil.copyfile(db, copy)
    for f in db.parent.iterdir():
        if f.name.startswith(db.name+".") and f.name.endswith(".pack"):
            shutil.copyfile(f, Path(str(copy)+f.name[len(db.name):]))
    info = invoke("info",pin)["result"]
    assert info["stories"] == 10000
    baseline = observe(pin,"before")
    disabled = invoke("authority",pin,"--enabled","false")["result"]["pin"]
    off = observe(disabled,"withdrawn")
    enabled = invoke("authority",disabled,"--enabled","true")["result"]["pin"]
    restored = observe(enabled,"restored")
    assert pin != disabled != enabled and baseline["row_pin"] == restored["row_pin"]
    assert {k:v for k,v in baseline.items() if k!="pin"} == {k:v for k,v in restored.items() if k!="pin"}
    assert -math.log2(off["mass"][177]) == identity["gold_bits_all_arms"][7]
    assert -math.log2(baseline["mass"][177]) == identity["gold_bits_all_arms"][13]
    stages = baseline["evidence"]["stages"]
    assert len(stages) == 3
    for stage, arm in zip(stages, [7,11,13], strict=True):
        assert stage["top"] == 177 and -math.log2(stage["probability"]) == identity["gold_bits_all_arms"][arm]
    witnesses = baseline["evidence"]["items"]
    single, = [w for w in witnesses if w["definition"] == stages[-1]["definition"]]
    report = dict(engine=info["engine"],parent=pin,disabled=disabled,restored=enabled,
                          row_pin=baseline["row_pin"],outcomes=len(baseline["mass"]),
                          witness_count=len(witnesses),stages=stages,extension_witness=single,
                          outcome_form=baseline["forms"][single["outcome"]],
                          withdrawal_probability=off["mass"][177],exact_restoration=True)
    reference = json.loads(Path(__file__).with_name("foundation2.json").read_bytes())
    # A different publication history can change commit pins. Do not conflate them.
    assert parent_equal_or_reproduced(reference,report)
    print(json.dumps(report,indent=2))
