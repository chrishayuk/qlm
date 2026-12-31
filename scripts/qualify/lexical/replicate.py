"""Curate four disjoint panels from the already exposed training stream.

Use the same locked Rust example for every score. Neither the reserved
championship nor any validation shard is an input. Output only aggregates.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def panels(train, held):
    manifest = json.loads(Path(__file__).with_name("natural.json").read_text())
    data = Path(train).read_bytes()
    history = Path(held).read_bytes()
    if (hashlib.sha256(data).hexdigest() != manifest["training_stream"] or
            hashlib.sha256(history).hexdigest() != manifest["panel"]):
        raise ValueError("expected frozen training stream and exposed panel")
    docs = data.decode("utf-8").split("\0")
    if len(docs) != 100000:
        raise ValueError("expected 100,000 training stories")

    def identity(s):
        return " ".join(s.lower().split())

    used = {identity(s) for s in docs[:1000] + json.loads(history)}
    for start in (20000, 40000, 60000, 80000):
        group = []
        for i in range(start, start + 2000):
            key = identity(docs[i])
            if key and key not in used:
                group.append(docs[i])
                used.add(key)
            if len(group) == 1100:
                break
        if len(group) != 1100:
            raise ValueError("insufficient distinct origins")
        yield start, i + 1 - start, group


def replicate(worker, train, held):
    for start, consumed, group in panels(train, held):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit, panel = root / "fit", root / "panel"
            fit.write_bytes("\0".join(group[:1000]).encode())
            panel.write_bytes(json.dumps(group[1000:], ensure_ascii=False).encode())
            for mode in ("ladder", "permuted"):
                output = subprocess.check_output(
                    [worker, mode, root / (mode + ".db"), fit, panel], timeout=120)
                row = json.loads(output)
                row.update(start=start, consumed=consumed)
                print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    replicate(*sys.argv[1:])
