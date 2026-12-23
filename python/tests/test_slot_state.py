"""Compare composed slot prediction and state with StateBackend.

Supply a directory containing learned_em and learned_consume. Each
checkpoint must include the matching base, slot rules and tables.
The historical boost is only a codec and Rust test reference. Composition
refuses it. No reference decision enters the engine.

    QLM_ARCH=../esoteric/q-lm-arch python python/tests/test_slot_state.py CHECKPOINTS
"""
import argparse, hashlib, json, os, pickle, sys, tempfile, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
invocation_dir = os.getcwd()
os.chdir(A)
import port_fixtures  # noqa: E402
import state as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("checkpoints")
ap.add_argument("--base", default="docs/tables/explore/candidates/dv3-ro100k-engine.json")
ap.add_argument("--qa", type=int, default=30, help="QA documents of runs/explore/arch033-qa-full.txt")
ap.add_argument("--out", default=None)
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


COMMON = {"ctx_state": True, "base_spec": args.base, "rho": 0.5, "k": 64, "det_thr": 0.3, "ent_by_class": 0.5,
          "topic": True}
CONFIGS = {
    "learned_em": dict(COMMON, gamma=0.0, carry=True, recency=0.5, stats="runs/explore/arch038-stats-em.pkl",
                       lam_a=0.1, lam_b=4.0, post_k=50.0, lam_em=True),
    "learned_consume": dict(COMMON, gamma=0.0, carry=True, recency=0.5, stats="runs/explore/arch035-stats.pkl",
                            lam_a=0.1, lam_b=4.0, post_k=50.0, consume=True),
}


def qa_docs(n):
    docs, cur = [], []
    for line in open("runs/explore/arch033-qa-full.txt"):
        cur.append(line.strip())
        if line.startswith(("answer :", "a :")) or (len(cur) > 1 and cur[-2].endswith("?") and not line.startswith(("answer", "a :"))):
            docs.append(cur); cur = []
        if len(docs) == n:
            break
    return docs


qa = qa_docs(args.qa)
texts = port_fixtures.docs(4) + [" ".join(d) for d in qa]
tmp = tempfile.mkdtemp()


for name, spec in CONFIGS.items():
    path = os.path.join(tmp, name + ".json"); json.dump(spec, open(path, "w"))
    be = S.StateBackend(path)
    model = qlm.load(os.path.join(invocation_dir, args.checkpoints, name))
    stack = model.sections.composed()
    assert list(model.sections.composition) == ["slots"]

    def native(limit):
        return stack.session(model.engine, limit)

    tab = model.sections.slot_tables()
    stats = be.stats
    check(tab is not None and tab.tables() == (stats["n"], stats["hit"], stats.get("lam_em", {}),
                                               stats["cls"], stats["post"]),
          f"{name}: every checkpoint count and fitted override equals the historical source")
    rows = hashlib.sha256()
    worst, changed, npos, state_ok = 0.0, 0, 0, True
    for t in texts:
        ids = be.encode(t)
        ref, rs = be.session(len(ids) + 2), native(len(ids) + 2)
        # base_log_probs includes every base-vocabulary stage, including
        # slots. Observe the same frozen engine with no stage attached.
        bare = model.engine.story_session(len(ids) + 2, None)
        for x in ids:
            a, b = np.asarray(ref.next_log_probs()), rs.next_log_probs()
            rows.update(np.asarray(b, dtype="<f8").tobytes())
            worst = max(worst, float(np.abs(a - b).max()))
            changed += bool(np.abs(b - np.asarray(bare.next_log_probs())).max() > 1e-9)
            npos += 1
            bare.push_unscored(x)
            ref.push_unscored(x); rs.push_unscored(x)
        want = {e: {c: (w, tw) for c, (w, tw) in sl.items()} for e, sl in ref.state.items()}
        state_ok &= want == {e: dict(sl) for e, sl in rs.slot_state().items()}
    check(worst < 1e-9 and state_ok and changed > 0, f"{name}: {npos} positions ({changed} changed by the state), max |diff| {worst:.2e}; states equal {state_ok}")
    print(f"{name} native rows sha256 {rows.hexdigest()}")
    rep = {"native_rows_sha256": rows.hexdigest(), "positions": npos, "changed": changed, "max_abs_diff": worst, "states_equal": bool(state_ok)}

    # greedy answers after each QA question
    agree = n = 0
    for d in qa:
        q = [i for i, l in enumerate(d) if l.endswith("?")]
        if not q:
            continue
        ids = be.encode(" ".join(d[:q[-1] + 1]))
        outs = []
        for mk in (lambda: be.session(len(ids) + 12), lambda: native(len(ids) + 12)):
            s = mk()
            for x in ids:
                s.push_unscored(x)
            o = []
            for _ in range(8):
                x = int(np.argmax(s.next_log_probs())); o.append(x); s.push_unscored(x)
            outs.append(o)
        agree += outs[0] == outs[1]; n += 1
        if n == 1:
            print(f"    {name} greedy: {d[q[-1]]} -> {be.decode(outs[1])!r}")
    check(agree == n, f"{name}: greedy answers identical on {agree}/{n} QA documents")
    rep["greedy_identical"] = f"{agree}/{n}"

    # throughput
    for label, mk in (("python", lambda m: be.session(m)), ("rust", lambda m: native(m)),
                      ("engine", lambda m: be.inner.session(m))):
        tot = cnt = 0; t0 = time.time()
        for t in texts:
            ids = be.encode(t); s = mk(len(ids) + 2)
            for x in ids:
                tot += s.push(x); cnt += 1
        rep[f"{label}_tok_s"] = cnt / (time.time() - t0)
        rep[f"{label}_bits"] = -tot / cnt / np.log(2)
    for label in ("python", "rust"):
        rep[f"{label}_state_us_per_token"] = (1 / rep[f"{label}_tok_s"] - 1 / rep["engine_tok_s"]) * 1e6
    print(name, rep)
    if tab is not None:
        rep["tables_bytes_rust"] = tab.nbytes
        rep["tables_pickle_bytes"] = len(pickle.dumps(be.stats))
    report[name] = rep

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
