"""N0a-r2x control (registration N0a-r2x-REGISTRATION), checked before any measure is read.

(a) The base is N0a-r2's: ein, eq1, m, bb, w and the vocabulary are byte-identical (manifest sha256 per array).
(b) Checked by storybits_n0 --base-only: the checkpoint's base alone scores the dev mask bit-identically to N0a-r2.
(c) On the first CHECK_POSITIONS held-out positions, the composed session's log-probability of each token equals
    this harness's own log_linear: fit_n0a_x.objective's formula, pinned by its tests, over the base row
    (BlockModel.states @ w) and qlm.learn.ExactMemory.dist. No transitional name is used.

    python3 -B control_x.py PKG NEW_CKPT N0A_R2_CKPT POPULATION_DIR HELDOUT_DIR OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import fit_n0a as base
import fit_n0a_x as fx

CHECK_POSITIONS = 100
TOLERANCE = 1e-12


def log_linear(base_lp, mem_p, k, w, floor):
    """The registered formula: log softmax(k * base + w * log max(mem, floor))."""
    z = k * base_lp + w * np.log(np.maximum(mem_p, floor))
    mx = z.max()
    return z - (mx + np.log(np.exp(z - mx).sum()))


def arrays_identical(new, old, names=fx.BASE_ARRAYS):
    a, b = (json.loads(Path(c, "manifest.json").read_text())["arrays"] for c in (new, old))
    out = {n: a[n]["sha256"] == b[n]["sha256"] for n in names}
    out["vocabulary"] = Path(new, "vocab.txt").read_bytes() == Path(old, "vocab.txt").read_bytes()
    return out


def memory_identical(new, ref):
    """The exact-memory arrays of two composed checkpoints, byte for byte (manifest sha256)."""
    a, b = (json.loads(Path(c, "manifest.json").read_text())["arrays"] for c in (new, ref))
    names = sorted(n for n in a if n.startswith("exact_memory"))
    if not names or names != sorted(n for n in b if n.startswith("exact_memory")):
        return {"exact_memory arrays": False}
    return {n: a[n]["sha256"] == b[n]["sha256"] for n in names}


def composed_check(qlm, learn, new, n0a_r2, population_dir, heldout_dir, base_id=fx.N0A_R2_ID):
    man, arrays, vocab = fx.verify_base(n0a_r2, base_id)
    cfg = json.loads(Path(new, "manifest.json").read_text())["config"]
    ex = cfg["mixture"]["exact"]
    k, w, floor = float(ex["k_base"]), float(ex["w"]), float(ex["floor"])
    mc = cfg["exact_memory"]
    wid = {t: i for i, t in enumerate(vocab)}
    end = len(vocab)
    pop = base.load_population(population_dir)
    stream = fx.memory_stream(base.encode(pop["statistics"], wid) + base.encode(pop["readout"], wid), end)
    mem = learn.ExactMemory(stream, end + 1, order=int(mc["order"]), discount=float(mc["discount"]),
                            floor=float(mc["floor"]))
    hman = json.loads(Path(heldout_dir, fx.HELDOUT_MANIFEST).read_text())[fx.HELDOUT_ROLE]
    htext = Path(heldout_dir, hman["text"])
    story = fx.documents(htext.read_text().splitlines(), Path(str(htext) + ".story").read_text().splitlines())[0]
    model, _ = qlm.block.open_checkpoint(str(n0a_r2))
    seqs = [[wid.get(t, wid[base.UNKNOWN]) for t in s] + [end] for s in story]
    session = qlm.load(str(new)).session(sum(map(len, seqs)) + 8)
    history, diffs, n = [end], [], 0
    for s in seqs:
        x, _ = model.states([s])
        rows = np.asarray(learn.linear_log_probs(np.asarray(x), arrays["w"]))
        for j, t in enumerate(s):
            if n == CHECK_POSITIONS:
                break
            mine = log_linear(rows[j], np.asarray(mem.dist(history)), k, w, floor)[t]
            engine_lp = session.push(t, "observed")
            diffs.append(abs(float(engine_lp) - float(mine)))
            history.append(t)
            n += 1
        if n == CHECK_POSITIONS:
            break
    return dict(positions=n, max_abs_diff=max(diffs), tolerance=TOLERANCE, passed=n == CHECK_POSITIONS
                and max(diffs) <= TOLERANCE, k_base=k, w=w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("package", "new", "n0a_r2", "population_dir", "heldout_dir", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--base-id", default=fx.N0A_R2_ID, help="the base checkpoint the new one is built on")
    p.add_argument("--identical-to", type=Path, help="a reference whose ein, eq1, m, bb and vocabulary must match")
    p.add_argument("--memory-as", type=Path, help="a composed reference whose exact-memory arrays must match")
    a = p.parse_args()
    sys.path.insert(0, str(a.package))
    import qlm
    from qlm import learn
    result = dict(engine=qlm.ENGINE_REVISION, arrays=arrays_identical(a.new, a.n0a_r2),
                  composed=composed_check(qlm, learn, a.new, a.n0a_r2, a.population_dir, a.heldout_dir, a.base_id))
    if a.identical_to:
        result["stages_vs_reference"] = arrays_identical(a.new, a.identical_to, ("ein", "eq1", "m", "bb"))
    if a.memory_as:
        result["memory_vs_reference"] = memory_identical(a.new, a.memory_as)
    result["passed"] = (all(result["arrays"].values()) and result["composed"]["passed"]
                        and all(result.get("stages_vs_reference", {}).values())
                        and all(result.get("memory_vs_reference", {}).values()))
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
