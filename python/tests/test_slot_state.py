"""The slot memory (qlm.SlotSession, qlm.SlotTables) on the real engine candidate and the real
statistics tables, against the research implementation q-lm-arch v6/state.py (StateBackend):

- three configurations over dv3-ro100k-engine:
  `learned_em` (the state settings of the frozen ov-st-mix4em: fitted λ, carry, recency 0.5,
  ρ 0.5, post-read continuation), `learned_consume` (the st-s5k read: count-ratio λ with
  consumption) and `boost` (the fixed γ read of ARCH-032);
- every position of the documents: full next-token distributions (max abs diff) and the state
  after every document;
- greedy answers after each QA document's question;
- throughput (tokens/s, scoring) and table memory.

The caller's decisions the engine deliberately does not make (which sentence words are the
subject and the focus, the question word, whether a sentence writes) are taken from the
reference's own rules (`_StS._subject`, `_StS._focus`) on a shadow session run in lockstep.

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_slot_state.py [--qa 30]
"""
import argparse, json, os, pickle, sys, tempfile, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
import port_fixtures  # noqa: E402
import state as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="docs/tables/explore/candidates/dv3-ro100k-engine.json")
ap.add_argument("--qa", type=int, default=30, help="QA documents of runs/explore/arch033-qa-full.txt")
ap.add_argument("--out", default=None)
args = ap.parse_args()
fails, report = [], {}


# One Entity per word, created at its first mention: the identity policy the slot memory declares (C3, S2a).
IDENTITY = {"lexical": 1.0, "introduced": 1.0, "introduced_beside": 0.0, "max_candidates": 1, "max_assignments": 1}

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
    "boost": dict(COMMON, gamma=1.0, carry=True, recency=0.5),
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


def tables(be):
    st, ctx = be.stats, 2
    return qlm.SlotTables(ctx, st["n"], st["hit"], st["cls"], st["post"], a=be.lam_a, b=be.lam_b, n_classes=be.n_cls,
                          post_k=be.post_k, beta=be.beta, lam=st.get("lam_em") if be.use_em else None)


T_RUST = [0.0]  # seconds spent in the engine's slot calls (next_log_probs / boost, push, commit)


class RustState:
    """The composition under test: engine story session -> qlm.SlotSession, with the caller's
    decisions taken from a shadow reference session (no model) run in lockstep."""

    def __init__(self, be, tab, max_tokens):
        self.be, self.s = be, be.inner.session(max_tokens)
        V = be.n_vocab
        cls = np.zeros(V, np.int64); n = min(V, len(be.cls)); cls[:n] = be.cls[:n]
        self.m = qlm.SlotSession(cls, np.asarray(be.content[:V], bool), np.asarray(be.ent[:V], bool), be.END, max_tokens,
                                 recency=be.recency, rho=be.rho, carry=be.carry, consume=be.consume,
                                 max_versions=4, identity=IDENTITY, tables=tab)
        self.shadow = S._StS(be, None)
        self.focus = []  # the current sentence's focus (the caller's decision), kept between tokens

    def next_log_probs(self):
        lp = np.asarray(self.s.next_log_probs())
        focus = self.focus
        t0 = time.perf_counter()
        if self.be.stats is not None:
            out = self.m.next_log_probs(lp, focus, self.shadow.prev_q)
        else:
            out = self.m.boost(lp, focus, self.be.gamma) if self.be.gamma else lp
        T_RUST[0] += time.perf_counter() - t0
        return out

    def push_unscored(self, t):
        t = int(t); sh = self.shadow
        self.s.push_unscored(t)
        t0 = time.perf_counter()
        self.m.push(t, self.focus)
        T_RUST[0] += time.perf_counter() - t0
        if t == self.be.END:
            toks = list(sh.cur)
            write = bool(toks) and not (self.be.qmark is not None and self.be.qmark in toks)
            subject, carry = sh._subject(toks) if write else None, sh._focus(toks)
            t0 = time.perf_counter()
            self.m.commit(subject, write, carry)
            T_RUST[0] += time.perf_counter() - t0
        sh.push_unscored(t)
        self.focus = sh._focus(sh.cur)  # the focus depends on the sentence so far and the state

    def push(self, t):
        lp = float(self.next_log_probs()[t]); self.push_unscored(t); return lp


for name, spec in CONFIGS.items():
    path = os.path.join(tmp, name + ".json"); json.dump(spec, open(path, "w"))
    be = S.StateBackend(path)
    tab = tables(be) if be.stats is not None else None
    worst, changed, npos, state_ok = 0.0, 0, 0, True
    for t in texts:
        ids = be.encode(t)
        ref, rs = be.session(len(ids) + 2), RustState(be, tab, len(ids) + 2)
        for x in ids:
            a, b = np.asarray(ref.next_log_probs()), rs.next_log_probs()
            worst = max(worst, float(np.abs(a - b).max()))
            changed += bool(np.abs(a - np.asarray(rs.s.next_log_probs())).max() > 1e-9); npos += 1
            ref.push_unscored(x); rs.push_unscored(x)
        want = {e: {c: (w, tw) for c, (w, tw) in sl.items()} for e, sl in ref.state.items()}
        state_ok &= want == {e: dict(sl) for e, sl in rs.m.state().items()}
    check(worst < 1e-9 and state_ok, f"{name}: {npos} positions ({changed} changed by the state), max |diff| {worst:.2e}; states equal {state_ok}")
    rep = {"positions": npos, "changed": changed, "max_abs_diff": worst, "states_equal": bool(state_ok)}

    # greedy answers after each QA question
    agree = n = 0
    for d in qa:
        q = [i for i, l in enumerate(d) if l.endswith("?")]
        if not q:
            continue
        ids = be.encode(" ".join(d[:q[-1] + 1]))
        outs = []
        for mk in (lambda: be.session(len(ids) + 12), lambda: RustState(be, tab, len(ids) + 12)):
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
    for label, mk in (("python", lambda m: be.session(m)), ("rust", lambda m: RustState(be, tab, m)),
                      ("engine", lambda m: be.inner.session(m))):
        tot = cnt = 0; t0 = time.time(); T_RUST[0] = 0.0
        for t in texts:
            ids = be.encode(t); s = mk(len(ids) + 2)
            for x in ids:
                tot += s.push(x); cnt += 1
        rep[f"{label}_tok_s"] = cnt / (time.time() - t0)
        rep[f"{label}_bits"] = -tot / cnt / np.log(2)
        if label == "rust":
            rep["rust_state_us_per_token"] = T_RUST[0] / cnt * 1e6
    rep["python_state_us_per_token"] = (1 / rep["python_tok_s"] - 1 / rep["engine_tok_s"]) * 1e6
    print(f"    {name}: tok/s python {rep['python_tok_s']:.0f}, rust {rep['rust_tok_s']:.0f}, engine {rep['engine_tok_s']:.0f}; "
          f"bits python {rep['python_bits']:.6f}, rust {rep['rust_bits']:.6f}, engine {rep['engine_bits']:.6f}; "
          f"state cost per token: python {rep['python_state_us_per_token']:.0f} us, engine slot calls {rep['rust_state_us_per_token']:.0f} us "
          f"(the rust tok/s includes the shadow reference session that supplies the caller's decisions)")
    if tab is not None:
        rep["tables_bytes_rust"] = tab.nbytes
        rep["tables_pickle_bytes"] = len(pickle.dumps(be.stats))
    report[name] = rep

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
