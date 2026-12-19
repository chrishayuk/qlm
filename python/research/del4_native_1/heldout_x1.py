"""Held-out acquisition split for N0a-r2 + exact_memory: fits only the mixture's k_base and w.

It is whole stories of the acquisition source new.txt, IDs [40000, 42000). That is disjoint from native-0's
statistics [0, 5000) and readout [20000, 30000) slices, and never development or benchmark text. Its use
waits for delivery's overlap check.

    python3 -B heldout_x1.py SOURCE_ROOT OUT_DIR
"""
import argparse
import hashlib
import json
from pathlib import Path

from population0 import SLICES, write_slice
from preflight import FILES

HELDOUT = (FILES[1][0], "mixture-heldout", 40000, 42000)


def disjoint(slice_, others=SLICES):
    """True when slice_ shares no source IDs with any slice of the same source."""
    name, _, low, high = slice_
    return all(n != name or high <= a or b <= low for n, _, a, b in others)


def build(root, out_dir):
    if not disjoint(HELDOUT):
        raise ValueError("held-out split overlaps a native-0 slice")
    out_dir.mkdir(parents=False, exist_ok=False)
    name, role, low, high = HELDOUT
    manifest = {role: write_slice(root, name, low, high, out_dir / role)}
    body = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out_dir / "population-heldout-x1.json").write_text(body)
    return manifest, hashlib.sha256(body.encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_root", type=Path)
    p.add_argument("out_dir", type=Path)
    a = p.parse_args()
    manifest, digest = build(a.source_root, a.out_dir)
    print(json.dumps(dict(manifest_sha256=digest, **manifest), indent=2))
