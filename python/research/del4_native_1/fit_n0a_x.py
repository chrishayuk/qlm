"""N0a-r2x-graph-fit: N0a-r2's base model plus the counted exact-context memory, composed log-linearly (one change).

The original N0a-r2x registration covers the historical flat stream only.
This document-reset variant is unqualified. Fitting remains paused. The base arrays are N0a-r2's (checkpoint
bfae69e1), verified per array and written as they are. The added parts are the engine's:
- the memory, qlm.learn.ExactMemory, per story of population a753a386, each sentence followed by END,
  with B2Y's declared order, discount and floor;
- the mixture, log_linear, whose two scalars K and W are fitted by Rust on the cleared held-out split
  heldout-x1-a1 (58d253d6), never on dev;
- the composition, stages [exact_memory], exact_prefix [END].

Without --fit it checks the inputs and the engine API, prints the plan, and stops. --fit also requires AC
power and an output directory that does not exist yet.

    python3 -B fit_n0a_x.py PKG_PYTHON_DIR N0A_R2_CKPT POPULATION_DIR HELDOUT_DIR OUT_DIR [--fit]
"""
import argparse
from story_files import checked_stories, pinned_manifest
import json
import resource
import time
from pathlib import Path

import numpy as np

import fit_n0a as base

N0A_R2_ID = "bfae69e14653a6c7862c3b8c21971f937cdb2fe043b81aee2866bc793763a5a6"
BASE_ARRAYS = ("ein", "eq1", "m", "bb", "w")
HELDOUT_MANIFEST = "population-heldout-x1-a1.json"
HELDOUT_SHA256 = "58d253d621ede5e4eb54da4f5fc2f8bb8a542dc63c17b5fcc47c63eae4e00958"
HELDOUT_ROLE = "mixture-heldout"
# The constants are taken from b2y-frozen/ck (08a5777f, manifest ff35487c) config.exact_memory and
# mixture.exact. They were declared before the fit and are not tuned. K and W are fitted.
MEMORY = {"unit": "story", "sentence_end": "END", "acquisition_prefix": [],
          "order": 5, "discount": 0.75, "floor": 0.01,
          "source": "b2y-frozen/ck 08a5777f config.exact_memory (declared constants, not tuned)"}
MIXTURE_FLOOR = 1e-30
FIT = {"positions": 25000, "start": (1.0, 0.0), "maxiter": 100,
       "optimiser": "Rust L-BFGS with Armijo backtracking",
       "positions_rule": "first whole held-out stories while the running total stays within the cap"}


def verify_base(ckpt, expected_id=N0A_R2_ID):
    """The base's arrays and vocabulary, each array checked against its manifest sha256."""
    ckpt = Path(ckpt)
    man = json.loads((ckpt / "manifest.json").read_text())
    if man["checkpoint_id"] != expected_id:
        raise ValueError(f"{ckpt} is {man['checkpoint_id']}, not the declared base {expected_id}")
    arrays = {}
    for name in BASE_ARRAYS:
        entry = man["arrays"][name]
        path = ckpt / entry["file"]
        if base.sha256(path) != entry["sha256"]:
            raise ValueError(f"array {name} does not match its manifest")
        arrays[name] = np.load(path)
    if set(man["arrays"]) != set(BASE_ARRAYS):
        raise ValueError(f"N0a-r2 has arrays {sorted(man['arrays'])}, expected {sorted(BASE_ARRAYS)}")
    vocab = (ckpt / "vocab.txt").read_text().split("\n")
    vocab = vocab[:-1] if vocab[-1] == "" else vocab
    return man, arrays, vocab


def memory_documents(pop, wid, end):
    """Keep the registered sentence encoding. Every story starts a new document, including at a role boundary."""
    docs = []
    for role in ("statistics", "readout"):
        for story in pop[role]:
            if not story or not all(story):
                raise ValueError("empty story or sentence in exact memory population")
            sentences = base.with_end(base.encode(story, wid), end)
            docs.append([token for sentence in sentences for token in sentence])
    return docs


def build_memory(learn, docs, end, config):
    return learn.ExactMemory.from_documents(docs, end + 1, order=int(config["order"]),
                                            discount=float(config["discount"]), floor=float(config["floor"]))


def heldout_stories(directory):
    manifest = pinned_manifest(directory, HELDOUT_MANIFEST, HELDOUT_SHA256)
    stories = checked_stories(directory, manifest.get(HELDOUT_ROLE), HELDOUT_ROLE)
    return [[line.split() for line in lines] for _, lines in stories]


def take_positions(stories, cap, start=0):
    """Whole stories from index start while the positions (words plus one END a sentence) stay within cap.
    Returns (stories taken, index after them, positions)."""
    taken, n, i = [], 0, start
    while i < len(stories):
        k = sum(len(s) + 1 for s in stories[i])
        if n + k > cap:
            break
        taken.append(stories[i])
        n += k
        i += 1
    if not taken:
        raise ValueError("no whole story fits the position cap")
    return taken, i, n


def engine(package):
    qlm, learn = base.engine(package)
    if not hasattr(learn, "native_mixture"):
        raise RuntimeError("engine lacks native_mixture")
    if not hasattr(getattr(learn, "ExactMemory", None), "from_documents"):
        raise RuntimeError(f"engine {qlm.ENGINE_REVISION} lacks ExactMemory.from_documents")
    if "exact_prefix" not in (qlm.block.write_sections.__text_signature__ or ""):
        raise RuntimeError("write_sections lacks exact_prefix (the admission)")
    return qlm, learn


def run(package, n0a_r2, population_dir, heldout_dir, out_dir, do_fit, base_id=N0A_R2_ID, name="N0a-r2x-graph-fit"):
    qlm, learn = engine(package)
    so = Path(package) / base.ENGINE_SO
    man, arrays, vocab = verify_base(n0a_r2, base_id)
    pop = base.load_stories(population_dir)
    if base.vocabulary([s for story in pop["statistics"] for s in story]) != vocab:
        raise ValueError("the population's vocabulary is not N0a-r2's")
    stories = heldout_stories(heldout_dir)
    fit_set, nxt, n_fit = take_positions(stories, FIT["positions"])
    check_set, _, n_check = take_positions(stories, FIT["positions"], nxt)
    wid = {w: i for i, w in enumerate(vocab)}
    end = len(vocab)
    docs = memory_documents(pop, wid, end)
    bounds = base.limits(FIT["positions"], 1_000_000_000, FIT["maxiter"])
    plan = dict(limits=bounds, engine=qlm.ENGINE_REVISION, engine_so_sha256=base.sha256(so), base=base_id,
                population=base.MANIFEST_SHA256, heldout=HELDOUT_SHA256, memory_tokens=sum(map(len, docs)),
                memory_documents=len(docs),
                memory=MEMORY, fit=FIT, fit_stories=len(fit_set), fit_positions=n_fit,
                check_stories=len(check_set), check_positions=n_check, out=str(out_dir), do_fit=do_fit)
    print(json.dumps(plan, indent=2), flush=True)
    if not do_fit:
        return plan
    if not base.on_ac_power():
        raise SystemExit("refused: not on AC power")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    log, t0 = [], time.time()

    def stage(name, **extra):
        log.append(dict(stage=name, wall_s=round(time.time() - t0, 1),
                        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **extra))
        print(json.dumps(log[-1]), flush=True)

    mem = build_memory(learn, docs, end, MEMORY)
    stage("memory", rows=list(mem.rows), nbytes=int(mem.nbytes), bits=int(mem.bits))
    model, sections = qlm.block.open_checkpoint(str(n0a_r2))
    if sections is not None:
        raise RuntimeError("N0a-r2 opened with sections")
    mix, stability = learn.native_mixture(model, mem, base.encoded_documents(fit_set, wid),
                                          base.encoded_documents(check_set, wid), FIT["start"],
                                          MIXTURE_FLOOR, [end], bounds)
    if mix["positions"] != n_fit or stability["positions"] != n_check:
        raise RuntimeError("mixture target counts differ from the prepared stories including END")
    stage("mixture fit", **mix)
    stage("stability check", **stability)
    mixture = {"exact": {"kind": "log_linear", "k_base": mix["k_base"], "w": mix["w"], "floor": MIXTURE_FLOOR},
               "mask_terms": []}
    sources = [{"path": f"{Path(population_dir).name}/{base.MANIFEST}", "sha256": base.MANIFEST_SHA256}]
    prov = {"exact_memory": {"writer": "del4_native_1/fit_n0a_x.py", "sources": sources,
                             "settings": base.decimal_strings(MEMORY)},
            "mixture": {"writer": "del4_native_1/fit_n0a_x.py",
                        "sources": [{"path": f"{Path(heldout_dir).name}/{HELDOUT_MANIFEST}", "sha256": HELDOUT_SHA256}],
                        "settings": base.decimal_strings({**FIT, "limits": bounds, "fit_positions": n_fit})},
            "composition": {"writer": "del4_native_1/fit_n0a_x.py", "sources": sources}}
    mp = dict(man["provenance"]["model"])
    mp["writer"] = "del4_native_1/fit_n0a_x.py"
    mp["sources"] = mp["sources"] + [{"path": str(n0a_r2), "sha256": base_id}]
    native = {"vocab": vocab, "arrays": arrays, "ints": {}, "config": {k: v for k, v in man["config"].items()
                                                                    if k in base.CONFIG_KEYS},
              "model_provenance": mp, "policies": base.POLICIES,
              "hashes": {"engine": plan["engine_so_sha256"], "population": base.MANIFEST_SHA256}}
    final = out_dir / name
    qlm.block.write_sections(None, str(final), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), provenance=prov,
                             native=native, exact=mem, exact_prefix=[end], mixture=mixture,
                             composition=["exact_memory"])
    stage("written")
    m = json.loads((final / "manifest.json").read_text())
    report = dict(plan, mixture_fit=mix, stability=stability, stages=log, checkpoint=str(final),
                  hashes=dict(checkpoint=m["checkpoint_id"], manifest_sha256=base.sha256(final / "manifest.json"),
                              engine_so=plan["engine_so_sha256"], config=m["provenance"]["hashes"]["config"],
                              population=base.MANIFEST_SHA256, heldout=HELDOUT_SHA256))
    (out_dir / "fit-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("n0a_r2", type=Path)
    p.add_argument("population_dir", type=Path)
    p.add_argument("heldout_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--base-id", default=N0A_R2_ID, help="the declared base checkpoint id")
    p.add_argument("--name", default="N0a-r2x-graph-fit")
    a = p.parse_args()
    run(a.package, a.n0a_r2, a.population_dir, a.heldout_dir, a.out_dir, a.fit, a.base_id, a.name)
