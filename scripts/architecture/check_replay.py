"""Compare a consumer's final successful responses with isolated stock qlm run.

Inputs are a checkpoint, successful distribution requests, and the consumer's
actual final JSONL responses (one per request, no startup header). Use only
reviewed binaries and inputs. A match is one control, never a native verdict.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def canonical(row):
    return json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":"))


def compare(requests, final, stock, revision, checkpoint):
    if not requests or len(requests) != len(final) or len(stock) != len(final) + 1:
        raise ValueError("empty panel or response count mismatch")
    header = stock[0]
    if header["engine_revision"] != revision or header["checkpoint_id"] != checkpoint:
        raise ValueError("stock revision or checkpoint mismatch")
    for i, (request, consumer, runtime) in enumerate(zip(requests, final, stock[1:]), 1):
        if request.get("distribution") is not True:
            raise ValueError(f"request {i} lacks a distribution")
        row = runtime.get("distribution", {})
        if not row.get("log_probs") or not row.get("evidence") or "ids" not in runtime:
            raise ValueError(f"missing stock evidence on row {i}")
        edits = runtime.get("interventions", [])
        if len(edits) != len(request.get("edits", [])):
            raise ValueError(f"incomplete edits on row {i}")
        if any(d.get("replay_equal") is not True for d in [row, *edits]):
            raise ValueError(f"runtime replay failure on row {i}")
        # Engine::run echoes request settings omitted by the CLI.
        if "settings" in consumer and "settings" not in runtime:
            settings = dict(max_tokens=request["max_tokens"], close=False, derivations=False,
                            ends=1, sample=None)
            expected = {k: request.get(k, v) for k, v in settings.items()}
            if canonical(consumer["settings"]) != canonical(expected):
                raise ValueError(f"unexpected request settings on row {i}")
            consumer = {k: v for k, v in consumer.items() if k != "settings"}
        if canonical(consumer) != canonical(runtime):
            raise ValueError(f"consumer and stock responses differ on row {i}")


def run(cli, model, wire, timeout):
    if model.is_symlink() or any(p.is_symlink() for p in model.rglob("*")):
        raise ValueError("checkpoint must be self-contained")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(model, root / "model")
        binary = shutil.copy2(cli, root / "qlm")
        return subprocess.run([binary, "run", "model"], cwd=root, input=wire,
                              env={"HOME": tmp, "TMPDIR": tmp, "LANG": "C"},
                              stdout=subprocess.PIPE, check=True, timeout=timeout).stdout


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "model", "requests", "responses"):
        parser.add_argument(name, type=Path)
    for name in ("revision", "checkpoint"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    args = parser.parse_args()
    wire = args.requests.read_bytes()
    final = args.responses.read_bytes()
    stock = run(args.cli, args.model, wire, args.timeout)
    compare(rows(wire), rows(final), rows(stock), args.revision, args.checkpoint)
    print(json.dumps(dict(rows=len(rows(wire)), revision=args.revision, checkpoint=args.checkpoint,
                          hashes={k: hashlib.sha256(b).hexdigest() for k, b in
                                  (("requests", wire), ("consumer", final), ("stock", stock))})))
