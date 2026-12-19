"""DEL4-native-0 integrity checks, run on a written checkpoint before any measurement is read.

1. No inherited parameters. No native array equals a reference array, compared by dtype,
   shape and data bytes. No informative row (two or more non-zero entries) of a 2-D native array equals a row of a reference
   array, which catches rows copied into a matrix of a different shape.
2. No inherited provenance. No dependency or source the native checkpoint records has a
   reference file's sha256 or a path the caller forbids.
3. No compatibility path. Each (package, checkpoint) pair that must be refused is opened in
   a fresh interpreter, which must raise. The refusal message is recorded.

Read-only. Never fits.

    python3 -B integrity.py NATIVE_DIR --reference DIR [--reference DIR ...]
        [--forbid-path SUBSTRING ...] [--refuse PKG_PYTHON_DIR=CHECKPOINT_DIR ...]
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REFUSE_TIMEOUT_S = 120
MIN_INFORMATIVE_NONZEROS = 2
PROBE = ("import sys; sys.path.insert(0, sys.argv[1]); import qlm\n"
         "try:\n    qlm.load(sys.argv[2])\nexcept Exception as e:\n"
         "    print(type(e).__name__ + ': ' + str(e)); sys.exit(3)\nsys.exit(0)\n")


def manifest(directory):
    return json.loads((Path(directory) / "manifest.json").read_text())


def arrays(directory):
    """{name: ndarray} for every array the manifest lists, after checking each file's sha256."""
    d = Path(directory)
    out = {}
    for name, entry in manifest(d)["arrays"].items():
        raw = (d / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"{d}: array {name} does not match its manifest sha256")
        out[name] = np.load(d / entry["file"], allow_pickle=False)
    return out


def _key(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()


def _row_keys(a):
    if a.ndim != 2:
        return {}
    a = np.ascontiguousarray(a, dtype=np.float64)
    # A row with fewer than two non-zero entries (a zero row, or a basis or constant row such as END's
    # [0, ..., 0, 1] in eq1) is fixed by construction and carries no learned information.
    return {hashlib.sha256(r.tobytes()).hexdigest(): i for i, r in enumerate(a)
            if np.count_nonzero(r) >= MIN_INFORMATIVE_NONZEROS}


def inherited_arrays(native, references):
    """[(native name, reference dir, reference name, 'array' | 'row i->j')] for every shared array or row."""
    found = []
    for ref_dir, ref in references.items():
        whole = {_key(a): n for n, a in ref.items()}
        rows = {}
        for n, a in ref.items():
            rows.update({k: (n, i) for k, i in _row_keys(a).items()})
        for name, a in native.items():
            if _key(a) in whole:
                found.append((name, ref_dir, whole[_key(a)], "array"))
            for k, i in _row_keys(a).items():
                if k in rows:
                    found.append((name, ref_dir, rows[k][0], f"row {i}->{rows[k][1]}"))
    return found


def _records(provenance):
    """Every {path, sha256} record anywhere in a provenance tree."""
    if isinstance(provenance, dict):
        if "sha256" in provenance:
            yield provenance
        for v in provenance.values():
            yield from _records(v)
    elif isinstance(provenance, list):
        for v in provenance:
            yield from _records(v)


def inherited_provenance(native_manifest, reference_dirs, forbidden_paths):
    ref_hashes = set()
    for d in reference_dirs:
        m = manifest(d)
        ref_hashes.add(hashlib.sha256((Path(d) / "manifest.json").read_bytes()).hexdigest())
        ref_hashes.update(e["sha256"] for e in m["arrays"].values())
        ref_hashes.update(r["sha256"] for r in _records(m.get("provenance", {})))
    found = []
    for r in _records(native_manifest.get("provenance", {})):
        path = str(r.get("path", ""))
        if r["sha256"] in ref_hashes:
            found.append((path, r["sha256"], "reference sha256"))
        found.extend((path, r["sha256"], f"forbidden path {f!r}") for f in forbidden_paths if f in path)
    return found


def refused(package_python_dir, checkpoint_dir, timeout=REFUSE_TIMEOUT_S):
    """(was refused, message). A load that succeeds is a failure of this check."""
    run = subprocess.run([sys.executable, "-I", "-B", "-c", PROBE, str(package_python_dir),
                          str(checkpoint_dir)], capture_output=True, text=True, timeout=timeout)
    if run.returncode not in (0, 3):
        raise RuntimeError(f"probe crashed ({run.returncode}): {run.stderr.strip()[-500:]}")
    return run.returncode == 3, run.stdout.strip()


def check(native_dir, reference_dirs, forbidden_paths=(), refusals=()):
    native = arrays(native_dir)
    refs = {str(d): arrays(d) for d in reference_dirs}
    report = dict(
        native=str(native_dir),
        native_manifest_sha256=hashlib.sha256((Path(native_dir) / "manifest.json").read_bytes()).hexdigest(),
        references=sorted(refs),
        inherited_arrays=inherited_arrays(native, refs),
        inherited_provenance=inherited_provenance(manifest(native_dir), reference_dirs, forbidden_paths),
        refusals=[])
    for package, ckpt in refusals:
        ok, message = refused(package, ckpt)
        report["refusals"].append(dict(package=str(package), checkpoint=str(ckpt), refused=ok, message=message))
    report["passed"] = (not report["inherited_arrays"] and not report["inherited_provenance"]
                        and all(r["refused"] and r["message"] for r in report["refusals"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--forbid-path", action="append", default=[])
    parser.add_argument("--refuse", action="append", default=[], help="PKG_PYTHON_DIR=CHECKPOINT_DIR")
    args = parser.parse_args()
    pairs = [tuple(map(Path, r.split("=", 1))) for r in args.refuse]
    result = check(args.native_dir, args.reference, args.forbid_path, pairs)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
