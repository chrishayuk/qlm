"""DEL4-native-0 N0a-minimal: embedding, least-squares relevance and penalised readout, from scratch.

Every mechanism is the engine's (qlm.learn). This file only orders the steps, holds the
declared settings and writes the result with the engine's native writer. Nothing is
inherited from B2Y: no array, no vocabulary file, no embedding file and no base checkpoint.

Without --fit it checks the inputs and the engine API, prints the plan, and stops.
--fit also requires AC power and an output directory that does not exist yet.

    python3 -B fit_n0a.py PKG_PYTHON_DIR POPULATION_DIR OUT_DIR [--fit]
"""
import argparse
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

MANIFEST = "population-native-0-a1.json"
MANIFEST_SHA256 = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f"
UNKNOWN = "<unk>"
ENGINE_SO = "qlm/_engine.abi3.so"
REQUIRED_API = ("embed_ppmi", "embed_svd", "relevance_inputs", "relevance_baseline_map",
                "relevance_fit", "linear_nll_grad_l2")

# Every setting, declared. Values follow B2Y's recipe where the stage is the same mechanism;
# hyperparameters are choices, not inherited parameters.
SETTINGS = {
    "embed": {"offsets": [-2, -1, 1, 2], "alpha": 0.75, "dims": 64, "oversample": 10,
              "power_iters": 20, "seed": 0, "max_sweeps": 64},
    "relevance": {"dq": 16, "norm_floor": 1e-12, "map_ridge_scale": 1e-3, "fit_ridge_scale": 1e-3,
                  "bands": [1, 3, 7], "fit_sentences": "all statistics sentences"},
    "readout": {"sentences": 30000, "lam_w": 1e-6, "lam_b": 1e-5, "maxiter": 300,
                "optimiser": "scipy L-BFGS-B over qlm.learn.linear_nll_grad_l2"},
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


def load_population(population_dir):
    d = Path(population_dir)
    if sha256(d / MANIFEST) != MANIFEST_SHA256:
        raise ValueError(f"{d / MANIFEST} is not the cleared population {MANIFEST_SHA256[:8]}")
    manifest = json.loads((d / MANIFEST).read_text())
    out = {}
    for role in ("statistics", "readout"):
        entry = manifest[role]
        if sha256(d / entry["text"]) != entry["text_sha256"]:
            raise ValueError(f"{role} text does not match the manifest")
        out[role] = [line.split() for line in (d / entry["text"]).read_text().splitlines()]
    return out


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


def check_targets(y, end, n_sentences):
    """Refuse a readout fit whose targets do not include END once per sentence."""
    count = int(np.sum(np.asarray(y) == end))
    if count != n_sentences:
        raise ValueError(f"END is a target {count} times, expected once per sentence ({n_sentences})")
    return count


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


def write(qlm, out, vocab, arrays, cfg, sources, hashes, readout_sentences, settings=None):
    native = {"vocab": vocab, "arrays": arrays, "ints": {}, "config": cfg,
              "model_provenance": {"writer": "del4_native_1/fit_n0a.py", "sources": sources,
                                   "absent_by_design": ABSENT_BY_DESIGN,
                                   "settings": decimal_strings(settings or SETTINGS),
                                   "readout_sentences": readout_sentences},
              "policies": POLICIES, "hashes": hashes}
    qlm.block.write_sections(None, str(out), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             provenance={}, native=native)  # keyed by section; native-0a writes none


def fit_readout(learn, x, y, v1, lam_w, lam_b, maxiter, tolerances=None):
    from scipy.optimize import minimize
    # The width is the vocabulary plus END, never the largest target seen: a word absent from
    # the fitted rows still needs its column.
    shape = (x.shape[1] + 1, v1)
    y = np.asarray(y, dtype=np.int64)
    if y.min() < 0 or y.max() >= v1:
        raise ValueError(f"targets outside 0..{v1 - 1}")

    def f(theta):
        value, grad = learn.linear_nll_grad_l2(x, y, theta.reshape(shape), lam_w, lam_b)
        return value, np.asarray(grad).ravel()

    result = minimize(f, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"maxiter": maxiter, **(tolerances or {})})
    return result.x.reshape(shape), dict(nll=float(result.fun), iterations=int(result.nit),
                                         converged=bool(result.success), message=str(result.message))


def run(package, population_dir, out_dir, do_fit, slice_=None, readout_maxiter=None, tolerances=None):
    """slice_ = (statistics sentences, readout sentences, maxiter) for a cost check, never a result.
    readout_maxiter and tolerances (L-BFGS-B ftol, gtol) override the declared readout settings; both are
    recorded in the model provenance."""
    settings = json.loads(json.dumps(SETTINGS))
    if readout_maxiter is not None:
        settings["readout"]["maxiter"] = readout_maxiter
    if tolerances:
        settings["readout"]["tolerances"] = tolerances
    qlm, learn = engine(package)
    so = Path(package) / ENGINE_SO
    pop = load_population(population_dir)
    vocab = vocabulary(pop["statistics"])
    wid = {w: i for i, w in enumerate(vocab)}
    stats, readout = encode(pop["statistics"], wid), encode(pop["readout"], wid)
    n_ro, maxiter = settings["readout"]["sentences"], settings["readout"]["maxiter"]
    if slice_ is not None:
        n_stats, n_ro, maxiter = slice_
        if min(slice_) < 1:
            raise ValueError("slice sizes must be positive")
        stats = stats[:n_stats]
    plan = dict(engine=qlm.ENGINE_REVISION, engine_so_sha256=sha256(so), population=MANIFEST_SHA256,
                vocabulary=len(vocab), statistics_sentences=len(stats),
                readout_sentences=min(n_ro, len(readout)), out=str(out_dir), fit=do_fit,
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
    # Stage checkpoint with a zero readout, in its own temporary directory outside the output tree.
    # It exists only so the engine can compute the readout's input states. It is recorded as a stage,
    # never measured, and deleted once the states are taken.
    tmp = Path(tempfile.mkdtemp(prefix="n0a-stage-"))
    try:
        scratch = tmp / "stage-zero-readout"
        write(qlm, scratch, vocab, {**arrays, "w": np.zeros((2 * d + 1, v1))}, cfg, sources, hashes, n_used)
        stage_id = json.loads((scratch / "manifest.json").read_text())["checkpoint_id"]
        model, sections = qlm.block.open_checkpoint(str(scratch))
        if sections is not None:
            raise RuntimeError("the stage checkpoint opened with sections; native-0a writes none")
        # states() takes each sequence exactly as given, unlike the relevance fits, which append END
        # themselves. The readout must see END as a target. N0a (a4e45671) was fitted without it: finding,
        # 19 Dec.
        x, y = model.states(with_end(readout[:plan["readout_sentences"]], len(vocab)))
        end_targets = check_targets(y, len(vocab), plan["readout_sentences"])
        del model, sections
    finally:
        shutil.rmtree(tmp)
    stage("states")
    log[-1]["stage_checkpoint_id"] = stage_id
    log[-1]["end_targets"] = end_targets
    ro = SETTINGS["readout"]
    w, fit = fit_readout(learn, np.asarray(x), np.asarray(y), v1, ro["lam_w"], ro["lam_b"], maxiter, tolerances)
    if w.shape != (2 * d + 1, v1):
        raise RuntimeError(f"readout is {w.shape}, expected {(2 * d + 1, v1)}")
    stage("readout")
    final = out_dir / ("slice-cost-check" if slice_ else "N0a-minimal")
    write(qlm, final, vocab, {**arrays, "w": w}, cfg, sources, hashes, n_used, settings)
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
                        help="L-BFGS-B convergence tolerances (recorded)")
    parser.add_argument("--slice", nargs=3, type=int, metavar=("STATS", "READOUT", "MAXITER"),
                        help="a bounded cost check on prefixes; its checkpoint is never measured")
    args = parser.parse_args()
    tol = dict(ftol=args.readout_tol[0], gtol=args.readout_tol[1]) if args.readout_tol else None
    run(args.package, args.population_dir, args.out_dir, args.fit, tuple(args.slice) if args.slice else None,
        args.readout_maxiter, tol)
