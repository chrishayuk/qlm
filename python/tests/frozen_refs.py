"""Pinning of the frozen nr7-em reference by sha256 (not a suite: the parity suites call `verify` at start).

The frozen reference is what a parity suite compares the engine against: the q-lm-arch files nr7-em.FROZEN.sha256 and
ov-st-mix4em.FROZEN.sha256 list (with their hashes), and the dependency manifest a checkpoint records
(provenance.dependencies: path and sha256; a path ``qlm:...`` is a file of this repository). `verify` re-hashes every
listed file now and fails on any difference, unless that file's drift is allowlisted with a reason in
frozen-drift-allowlist.json, pinned to both hashes: the one recorded and the one expected now. A path that membership
alone would accept (the earlier check) no longer passes with different contents.

    import frozen_refs; problems = frozen_refs.verify(QLM_ARCH, checkpoint_dir_or_None)
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", ".."))
ALLOWLIST = os.path.join(HERE, "frozen-drift-allowlist.json")
FROZEN = [f"docs/tables/explore/candidates/{c}.FROZEN.sha256" for c in ("nr7-em", "ov-st-mix4em")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def allowlist():
    """{path: {"recorded", "current", "reason"}}: each entry names both hashes and why the drift is harmless."""
    entries = json.load(open(ALLOWLIST))["drift"]
    for p, e in entries.items():
        if not (e.get("recorded") and e.get("current") and e.get("reason", "").strip()):
            raise ValueError(f"{ALLOWLIST}: {p} needs recorded, current and a reason")
    return entries


def recorded(arch, ckpt=None):
    """[(source, path, sha256)] from the FROZEN manifests and, given a checkpoint, its dependency manifest."""
    out = []
    for f in FROZEN:
        for line in open(os.path.join(arch, f)):
            if line.strip():
                h, p = line.split(None, 1)
                out.append((os.path.basename(f), p.strip(), h))
    if ckpt is not None:
        man = json.load(open(os.path.join(ckpt, "manifest.json")))
        for d in man["provenance"].get("dependencies") or []:
            out.append(("checkpoint dependencies", d["path"], d["sha256"]))
    return out


def resolve(arch, path):
    return os.path.join(ENGINE, path[len("qlm:"):]) if path.startswith("qlm:") else os.path.join(arch, path)


def verify(arch, ckpt=None):
    """Problems (empty: the frozen reference is what was recorded, or its drift is allowlisted). Also returns
    the allowlisted drifts seen, as (path, reason), and the number of files checked."""
    allow = allowlist()
    problems, allowed, seen = [], [], {}
    for source, path, want in recorded(arch, ckpt):
        f = resolve(arch, path)
        if not os.path.isfile(f):
            problems.append(f"{path} ({source}): missing at {f}")
            continue
        got = seen.setdefault(f, sha256(f))
        if got == want:
            continue
        e = allow.get(path)
        if e and e["recorded"] == want and e["current"] == got:
            allowed.append((path, e["reason"]))
        elif e and e["recorded"] == want:
            problems.append(f"{path} ({source}): drift is allowlisted to {e['current'][:12]}…, but the file is now "
                            f"{got[:12]}… (update frozen-drift-allowlist.json with a reason if this is intended)")
        else:
            problems.append(f"{path} ({source}): sha256 {got[:12]}… differs from the recorded {want[:12]}… and is not "
                            "allowlisted (python/tests/frozen-drift-allowlist.json)")
    return problems, sorted(set(allowed)), len(seen)


# The fresh arithmetic set (qlm-bench, seed 20261207): a PARITY input only. The engine and the research stack are run
# on its contexts and must agree; no Q-LM component is fitted, tuned or selected on it (it is not a training input).
# Its items are sealed by the benchmark track (not in any git repository); this pins the file by sha256.
FRESH_ARITH_NAME = "arithmetic-s20261207.jsonl"
FRESH_ARITH_SHA256 = "f5830407bbb6428d47d5c762d5118af1436a565d4a9d9c0add7554fab8d93e51"


def fresh_arithmetic(bench=None):
    """(path, None) for the verified fresh arithmetic set; (None, why) when it is absent (the caller skips the set and
    says so); raises ValueError when a file is found with a different sha256. Looked up in order: $QLM_FRESH_ARITH,
    $QLM_BENCH_ARTIFACTS/sealed/fresh-arithmetic-s20261207/, and (fallback, only if present) the old qlm-bench path
    BENCH/benchmarks/data/fresh/."""
    cands = [os.environ.get("QLM_FRESH_ARITH")]
    if os.environ.get("QLM_BENCH_ARTIFACTS"):
        cands.append(os.path.join(os.environ["QLM_BENCH_ARTIFACTS"], "sealed", "fresh-arithmetic-s20261207",
                                  FRESH_ARITH_NAME))
    if bench:
        cands.append(os.path.join(bench, "benchmarks", "data", "fresh", FRESH_ARITH_NAME))
    cands = [os.path.abspath(os.path.expanduser(c)) for c in cands if c]
    for c in cands:
        if os.path.isfile(c):
            got = sha256(c)
            if got != FRESH_ARITH_SHA256:
                raise ValueError(f"{c}: sha256 {got} is not the pinned fresh arithmetic set {FRESH_ARITH_SHA256}")
            return c, None
    return None, "the fresh arithmetic set is absent (looked in: " + (", ".join(cands) or "nothing given") + \
        "; set QLM_FRESH_ARITH or QLM_BENCH_ARTIFACTS)"
