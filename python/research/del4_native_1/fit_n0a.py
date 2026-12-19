"""DEL4-native-0 N0a-minimal: embedding, least-squares relevance and penalised readout, from scratch.

Historical experimental driver. Vocabulary and checkpoint orchestration
still require convergence before another fit. Nothing is
inherited from B2Y: no array, no vocabulary file, no embedding file and no base checkpoint.

Without --fit it checks the inputs and the engine API, prints the plan, and stops.
--fit also requires AC power and an output directory that does not exist yet.

    python3 -B fit_n0a.py PKG_PYTHON_DIR POPULATION_DIR OUT_DIR [--fit]
"""
import argparse
from story_files import checked_stories, pinned_manifest
import hashlib
import json
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

MANIFEST = "population-native-0-a1.json"
MANIFEST_SHA256 = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f"
UNKNOWN = "<unk>"
ENGINE_SO = "qlm/_engine.abi3.so"
REQUIRED_API = ("embed_ppmi", "embed_svd", "relevance_inputs", "relevance_baseline_map",
                "relevance_fit", "native_readout")

# Every setting, declared. Values follow B2Y's recipe where the stage is the same mechanism;
# hyperparameters are choices, not inherited parameters.
SETTINGS = {
    "embed": {"offsets": [-2, -1, 1, 2], "alpha": 0.75, "dims": 64, "oversample": 10,
              "power_iters": 20, "seed": 0, "max_sweeps": 64},
    "relevance": {"dq": 16, "norm_floor": 1e-12, "map_ridge_scale": 1e-3, "fit_ridge_scale": 1e-3,
                  "bands": [1, 3, 7], "fit_sentences": "all statistics sentences"},
    "readout": {"sentences": 30000, "lam_w": 1e-6, "lam_b": 1e-5, "maxiter": 300,
                "optimiser": "Rust L-BFGS with Armijo backtracking"},
    "read": {"top": 4, "soft": 4,
             "attention": {"selection": "all", "temp": "1.0", "weighting": "softmax"}},
    "vocabulary": "distinct tokens of statistics.txt, by descending count then word; "
                  "readout tokens outside it map to <unk>",
}
# Arrays omitted on purpose: the loader reads each absence as "no such stage", never as zeros.
ABSENT_BY_DESIGN = {"qb": "no query-band stage (format rule 6, DB-19)",
                    "values": "B2Y's dV came from transitional frozen-readout credit (principles 3)",
                    "context": "transitional credit (principles 3)", "heads": "transitional credit (principles 3)",
                    "roles": "deferred to N0-roles"}
# The format-3 model-config allow-list (#238 3bb28fc1). Anything else is refused as UnknownKey, so the
# settings go in the model provenance.
# The arm names the stages (attention, no memory), checked by the writer against the arrays.
ARM = "F1"
CONFIG_KEYS = frozenset({"arm", "d", "dq", "top", "bands", "soft", "use_att", "use_memory",
                         "memory_semantics", "attention"})
POLICIES = {k: None for k in ("search", "versions", "identity", "commit", "reweight", "wake", "retention")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_stories(population_dir):
    manifest = pinned_manifest(population_dir, MANIFEST, MANIFEST_SHA256)
    return {role: [[line.split() for line in lines]
                   for _, lines in checked_stories(population_dir, manifest.get(role), role)]
            for role in ("statistics", "readout")}


def vocabulary(sentences):
    counts = Counter(w for s in sentences for w in s)
    if UNKNOWN not in counts:
        raise ValueError(f"{UNKNOWN} does not occur in the statistics text")
    return sorted(counts, key=lambda w: (-counts[w], w))


def encode(sentences, wid):
    unk = wid[UNKNOWN]
    return [[wid.get(w, unk) for w in s] for s in sentences if s]


def with_end(sentences, end):
    """Each sentence followed by END, so the sentence end is a readout target."""
    out = [list(s) + [end] for s in sentences]
    if any(end in s[:-1] for s in out):
        raise ValueError("END inside a sentence")
    return out


def on_ac_power():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    return "AC Power" in out


def engine(package_python_dir):
    sys.path.insert(0, str(package_python_dir))
    import qlm
    from qlm import learn
    missing = [f for f in REQUIRED_API if not hasattr(learn, f)]
    if missing:
        raise RuntimeError(f"engine {qlm.ENGINE_REVISION} lacks {missing}")
    return qlm, learn


def config(d, dq):
    r = SETTINGS["read"]
    cfg = {"arm": ARM, "d": d, "dq": dq, "top": r["top"], "soft": r["soft"],
           "bands": SETTINGS["relevance"]["bands"], "use_att": True, "use_memory": False,
           "memory_semantics": None, "attention": r["attention"]}
    if set(cfg) != CONFIG_KEYS:
        raise ValueError(f"config keys {sorted(set(cfg) ^ CONFIG_KEYS)} differ from the format-3 allow-list")
    return cfg


def decimal_strings(value):
    """Reals as exact decimal strings (repr round-trips), since a hashed manifest holds no floats."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return {k: decimal_strings(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [decimal_strings(v) for v in value]
    raise TypeError(f"cannot record {type(value).__name__} in a manifest")


def native_parts(vocab, arrays, cfg, sources, hashes, readout_sentences, settings):
    return {"vocab": vocab, "arrays": arrays, "ints": {}, "config": cfg,
              "model_provenance": {"writer": "del4_native_1/fit_n0a.py", "sources": sources,
                                   "absent_by_design": ABSENT_BY_DESIGN,
                                   "settings": decimal_strings(settings or SETTINGS),
                                   "readout_sentences": readout_sentences},
              "policies": POLICIES, "hashes": hashes}


def encoded_documents(stories, wid, sentences=None):
    """Take a sentence-bounded prefix while retaining document boundaries."""
    docs = []
    for story in stories:
        if sentences == 0:
            break
        selected = story[:sentences]
        if not selected or not all(selected):
            raise ValueError("empty story or sentence")
        docs.append(encode(selected, wid))
        if sentences is not None:
            sentences -= len(selected)
    return docs


def limits(positions, values, iterations, tolerances=None):
    return dict(positions=positions, values=values, iterations=iterations, trials=32,
                memory=10, **({"ftol": 2.22e-9, "gtol": 1e-5} | (tolerances or {})))


def run(package, population_dir, out_dir, do_fit, slice_=None, readout_maxiter=None, tolerances=None):
    """slice_ = (statistics sentences, readout sentences, maxiter) for a cost check, never a result.
    readout_maxiter and tolerances (L-BFGS ftol, gtol) override the declared readout settings; both are
    recorded in the model provenance."""
    settings = json.loads(json.dumps(SETTINGS))
    if readout_maxiter is not None:
        settings["readout"]["maxiter"] = readout_maxiter
    if tolerances:
        settings["readout"]["tolerances"] = tolerances
    qlm, learn = engine(package)
    so = Path(package) / ENGINE_SO
    pop = load_stories(population_dir)
    statistics = [s for story in pop["statistics"] for s in story]
    vocab = vocabulary(statistics)
    wid = {w: i for i, w in enumerate(vocab)}
    stats = encode(statistics, wid)
    n_ro, maxiter = settings["readout"]["sentences"], settings["readout"]["maxiter"]
    if slice_ is not None:
        n_stats, n_ro, maxiter = slice_
        if min(slice_) < 1:
            raise ValueError("slice sizes must be positive")
        stats = stats[:n_stats]
    docs = encoded_documents(pop["readout"], wid, n_ro)
    bounds = limits(sum(len(s) + 1 for story in docs for s in story), 256_000_000, maxiter, tolerances)
    settings["readout"]["limits"] = bounds
    plan = dict(limits=bounds, engine=qlm.ENGINE_REVISION, engine_so_sha256=sha256(so), population=MANIFEST_SHA256,
                vocabulary=len(vocab), statistics_sentences=len(stats),
                readout_sentences=min(n_ro, sum(map(len, pop["readout"]))), out=str(out_dir), fit=do_fit,
                kind="SLICE COST CHECK - not a result" if slice_ else "N0a-minimal",
                slice=list(slice_) if slice_ else None, maxiter=maxiter)
    print(json.dumps(plan, indent=2), flush=True)
    if not do_fit:
        return plan
    if not on_ac_power():
        raise SystemExit("refused: not on AC power")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    log, t0 = [], time.time()

    def stage(name):
        log.append(dict(stage=name, wall_s=round(time.time() - t0, 1),
                        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(json.dumps(log[-1]), flush=True)

    e, r = SETTINGS["embed"], SETTINGS["relevance"]
    ppmi = learn.embed_ppmi(stats, len(vocab), e["offsets"], e["alpha"])
    emb = learn.embed_svd(*ppmi, e["dims"], e["oversample"], e["power_iters"], e["seed"], e["max_sweeps"])
    stage("embed")
    ein, eq1 = learn.relevance_inputs(emb, stats, r["dq"], r["norm_floor"])
    a_map = learn.relevance_baseline_map(ein, eq1, stats, r["map_ridge_scale"])
    m, bb = learn.relevance_fit(ein, eq1, a_map, stats, r["bands"], r["fit_ridge_scale"])
    stage("relevance")
    d, dq = ein.shape[1], r["dq"]
    cfg = config(d, dq)
    n_used = plan["readout_sentences"]
    hashes = {"engine": plan["engine_so_sha256"], "population": MANIFEST_SHA256}
    sources = [{"path": f"{Path(population_dir).name}/{MANIFEST}", "sha256": MANIFEST_SHA256}]
    arrays = {"ein": np.asarray(ein, np.float64), "eq1": np.asarray(eq1, np.float64),
              "m": np.asarray(m, np.float64), "bb": np.asarray(bb, np.float64)}
    v1 = len(vocab) + 1
    parts = native_parts(vocab, arrays, cfg, sources, hashes, n_used, settings)
    ro = settings["readout"]
    w, fit = learn.native_readout(parts, docs, [ro["lam_w"], ro["lam_b"]], bounds)
    if fit["positions"] != bounds["positions"]:
        raise RuntimeError("readout target count differs from the prepared sentences including END")
    if w.shape != (2 * d + 1, v1):
        raise RuntimeError(f"readout is {w.shape}, expected {(2 * d + 1, v1)}")
    stage("readout")
    final = out_dir / ("slice-cost-check" if slice_ else "N0a-minimal")
    parts["arrays"]["w"] = w
    qlm.block.write_sections(None, str(final), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             provenance={}, native=parts)
    stage("written")
    m = json.loads((final / "manifest.json").read_text())
    report = dict(plan, readout_fit=fit, stages=log, checkpoint=str(final),
                  hashes=dict(checkpoint=m["checkpoint_id"], manifest_sha256=sha256(final / "manifest.json"),
                              engine_so=plan["engine_so_sha256"], config=m["provenance"]["hashes"]["config"],
                              population=MANIFEST_SHA256))
    (out_dir / "fit-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="the engine package's python/ directory")
    parser.add_argument("population_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--readout-maxiter", type=int, help="override the declared readout maxiter (recorded)")
    parser.add_argument("--readout-tol", nargs=2, type=float, metavar=("FTOL", "GTOL"),
                        help="L-BFGS convergence tolerances (recorded)")
    parser.add_argument("--slice", nargs=3, type=int, metavar=("STATS", "READOUT", "MAXITER"),
                        help="a bounded cost check on prefixes; its checkpoint is never measured")
    args = parser.parse_args()
    tol = dict(ftol=args.readout_tol[0], gtol=args.readout_tol[1]) if args.readout_tol else None
    run(args.package, args.population_dir, args.out_dir, args.fit, tuple(args.slice) if args.slice else None,
        args.readout_maxiter, tol)
