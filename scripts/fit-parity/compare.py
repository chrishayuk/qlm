"""Is `qlm fit` bit-identical to the retired Python drivers? Verification only: nothing here enters a model.

Runs the two drivers unmodified from a checkout of e324a565 with its package built, then the qlm command on the same
bytes and settings, and compares every array, the vocabulary, the configuration and the mixture weights. Exit 0 only
when all are identical. Use run.sh, which builds the reference and removes it.

    REFERENCE/.venv/bin/python -B compare.py REFERENCE QLM POPULATION HELDOUT OUT [--slice STATS READOUT HELD]

--slice takes whole documents until each split has that many sentences. Without it the frozen inputs are used as they are.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CREATED = "2026-12-21T00:00:00Z"
DRIVERS = "python/research/del4_native_1"
PACKAGE = "crates/qlm-python/python"
READOUT_VALUES = "max_cached_values"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prefix(source, name, sentences, out):
    """Whole leading documents of one split, written under the same file names."""
    entry = json.loads((source / name).read_text())
    files = {}
    for role, wanted in sentences.items():
        text = entry[role]["text"]
        lines = (source / text).read_text().split("\n")
        ids = (source / f"{text}.story").read_text().split("\n")
        cut = min(wanted, len(ids) - 1)
        while cut < len(ids) and ids[cut] == ids[cut - 1]:
            cut += 1
        parts = {text: "\n".join(lines[:cut]), f"{text}.story": "\n".join(ids[:cut])}
        for file, data in parts.items():
            (out / file).write_text(data)
        files[role] = {"text": text, "text_sha256": digest(parts[text].encode()),
                       "story_ids_sha256": digest(parts[f"{text}.story"].encode())}
    manifest = json.dumps(files, indent=1).encode()
    (out / name).write_bytes(manifest)
    return digest(manifest)


def request(base, exact, population, heldout, readout):
    """The drivers' own settings, read from their modules, as a request."""
    s, held, r = base.SETTINGS, exact.HELDOUT_ROLE, readout["limits"]
    e, v = dict(s["embed"]), dict(s["relevance"])
    v.pop("fit_sentences")
    split = lambda path, sha, role: {"manifest": str(path), "sha256": sha, "role": role}
    pop = population / base.MANIFEST
    mix = base.limits(exact.FIT["positions"], exact.FIT[READOUT_VALUES], exact.FIT["maxiter"])
    return {
        "statistics": split(pop, base.MANIFEST_SHA256, "statistics"),
        "readout": split(pop, base.MANIFEST_SHA256, "readout"),
        "heldout": split(heldout / exact.HELDOUT_MANIFEST, exact.HELDOUT_SHA256, held),
        "model": {"arm": base.ARM, "composition": ["exact_memory"]},
        "min_count": 1, "embedding": e, "relevance": v, "read": s["read"],
        "readout_fit": {"sentences": s["readout"]["sentences"], "lam_w": s["readout"]["lam_w"],
                        "lam_b": s["readout"]["lam_b"], "limits": {**r, "at_limit": "fail"}},
        "exact_memory": {k: exact.MEMORY[k] for k in ("order", "discount", "floor")},
        "mixture": {"floor": exact.MIXTURE_FLOOR, "start": list(exact.FIT["start"]),
                    "limits": {**mix, "at_limit": "fail"}},
    }


def first_difference(a, b):
    import numpy as np
    x, y = np.load(a), np.load(b)
    if x.shape != y.shape or x.dtype != y.dtype:
        return f"{x.dtype}{x.shape} against {y.dtype}{y.shape}"
    bits = (x.view(np.uint64) != y.view(np.uint64)) if x.dtype == np.float64 else x != y
    at = tuple(int(i) for i in np.argwhere(bits)[0]) if bits.any() else None
    return f"{int(bits.sum())} of {x.size} differ, first at {at}: {x[at]!r} against {y[at]!r}" if at else "file bytes only"


def compare(reference, candidate):
    a, b = (json.loads((p / "manifest.json").read_text()) for p in (reference, candidate))
    same = True
    if set(a["arrays"]) != set(b["arrays"]):
        print("ARRAYS", sorted(set(a["arrays"]) ^ set(b["arrays"])))
        same = False
    for name in sorted(set(a["arrays"]) & set(b["arrays"])):
        # hash the files here: neither writer's own record is evidence
        x, y = (p / m["arrays"][name]["file"] for p, m in ((reference, a), (candidate, b)))
        x_sha, y_sha = digest(x.read_bytes()), digest(y.read_bytes())
        print(json.dumps({"array": name, "reference": x_sha, "qlm_fit": y_sha, "identical": x_sha == y_sha}))
        if x_sha != y_sha:
            print("DIFFERENCE", name, first_difference(x, y))
            same = False
    words = [digest((p / "vocab.txt").read_bytes()) for p in (reference, candidate)]
    print(json.dumps({"vocabulary": words, "identical": words[0] == words[1]}))
    print(json.dumps({"mixture": [m["config"]["mixture"]["exact"] for m in (a, b)]}))
    config = [json.dumps(m["config"], sort_keys=True) for m in (a, b)]
    print(json.dumps({"config_sha256": [digest(c.encode()) for c in config], "identical": config[0] == config[1]}))
    return same and words[0] == words[1] and config[0] == config[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("reference", "qlm", "population", "heldout", "out"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument("--slice", nargs=3, type=int, metavar=("STATS", "READOUT", "HELD"))
    p.add_argument("--readout-maxiter", type=int, help="the driver's option of the same name, given to both")
    a = p.parse_args()
    a.out.mkdir(parents=True)
    sys.path.insert(0, str(a.reference / DRIVERS))
    import fit_n0a as base
    import fit_n0a_x as exact
    if a.slice:
        stats, rows, held = a.slice
        population, heldout = a.out / "population", a.out / "heldout"
        population.mkdir()
        heldout.mkdir()
        # the drivers pin the frozen digests as module constants; a slice has its own
        base.MANIFEST_SHA256 = prefix(a.population, base.MANIFEST, {"statistics": stats, "readout": rows}, population)
        exact.HELDOUT_SHA256 = prefix(a.heldout, exact.HELDOUT_MANIFEST, {exact.HELDOUT_ROLE: held}, heldout)
    else:
        population, heldout = a.population, a.heldout
    package = a.reference / PACKAGE
    first = base.run(package, population, a.out / "reference-base", True, readout_maxiter=a.readout_maxiter)
    second = exact.run(package, first["checkpoint"], population, heldout, a.out / "reference", True,
                       base_id=first["hashes"]["checkpoint"], name="model")
    path = a.out / "request.json"
    path.write_text(json.dumps(request(base, exact, population, heldout, first), indent=1))
    subprocess.run([a.qlm, "fit", path, a.out / "model", a.out / "progress.jsonl", CREATED], check=True)
    print(json.dumps({"reference_engine": second["engine"], "qlm_sha256": digest(a.qlm.read_bytes()),
                      "reference_mixture": [second["mixture_fit"][k] for k in ("k_base", "w")]}))
    same = compare(Path(second["checkpoint"]), a.out / "model")
    print("IDENTICAL" if same else "DIFFERENT")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
