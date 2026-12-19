"""N0a-r2 control: the stages before the readout must reproduce N0a byte for byte (registration 9d995879).

    python3 -B control_r2.py N0A_CKPT N0A_R2_CKPT   (exit 0 only if every array named matches)
"""
import json
import sys
from pathlib import Path

ARRAYS = ("ein", "eq1", "m", "bb")


def entries(ckpt):
    return json.loads(Path(ckpt, "manifest.json").read_text())["arrays"]


def compare(a, b, names=ARRAYS):
    ea, eb = entries(a), entries(b)
    return {n: dict(n0a=ea[n]["sha256"], r2=eb[n]["sha256"], identical=ea[n]["sha256"] == eb[n]["sha256"]) for n in names}


if __name__ == "__main__":
    result = compare(sys.argv[1], sys.argv[2])
    vocab = Path(sys.argv[1], "vocab.txt").read_bytes() == Path(sys.argv[2], "vocab.txt").read_bytes()
    print(json.dumps(dict(arrays=result, vocabulary_identical=vocab), indent=2))
    raise SystemExit(0 if vocab and all(r["identical"] for r in result.values()) else 1)
