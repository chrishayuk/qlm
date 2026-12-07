"""Generates slot_state.json: reference runs of the contextual state (qlm_block::slots) from the
numpy reference q-lm-arch v6/state.py, session class _StS run unchanged, over synthetic
documents with a fixed seed.

The reference's backend is replaced by a stand-in holding synthetic data (masks, slot classes,
statistics tables) and its model by a stand-in session whose log-probabilities are a formula of
the position (raw_j = 3 sin(0.37 j + 0.1 pos), normalised), so the test can rebuild them. At
every position the fixture records the caller's decisions as the reference makes them (the
focus of the current sentence, the condition token, and at each END the subject, whether the
sentence writes, and the focus it carries) and the reference's output distribution; at each
document's end, the state.

    QLM_ARCH=<q-lm-arch checkout> python3 slot_state.py > slot_state.json
"""
import json, os, sys, types

import numpy as np

sys.path.insert(0, os.path.join(os.environ["QLM_ARCH"], "v6"))
import state as S  # noqa: E402

V, END, QM, COLON = 30, 29, 28, 27
PRON = {20, 21}
rng = np.random.default_rng(20261207)
cls = rng.integers(0, 6, size=V)
ent = np.zeros(V, bool); ent[:6] = True
content = np.zeros(V, bool); content[:19] = True


def base_lp(pos):
    raw = 3.0 * np.sin(0.37 * np.arange(V) + 0.1 * pos)
    return raw - (raw.max() + np.log(np.exp(raw - raw.max()).sum()))


class Inner:
    def __init__(self):
        self.pos = 0

    def next_log_probs(self):
        return base_lp(self.pos)

    def push_unscored(self, t):
        self.pos += 1


def sentence():
    n = int(rng.integers(2, 7))
    s = rng.choice(np.r_[np.arange(19), [20, 21, 22, 23]], size=n).tolist()
    r = rng.random()
    if r < 0.2:
        s = [int(rng.integers(0, 19)), COLON] + s  # a "label :"
    if r > 0.75:
        s = s + [QM]  # a question
    return [int(x) for x in s] + [END]


docs = [[t for _ in range(int(rng.integers(3, 9))) for t in sentence()] for _ in range(12)]
bigrams = sorted({(d[i - 1] if i > 0 else -1, d[i]) for d in docs for i in range(len(d))})


def tables(with_lam):
    pick = [bigrams[i] for i in rng.choice(len(bigrams), size=len(bigrams) // 2, replace=False)]
    n = {k: int(rng.integers(1, 20)) for k in pick}
    hit = {k: int(rng.integers(0, n[k] + 1)) for k in pick[: len(pick) // 2]}
    cl = {}
    for k in pick[: len(pick) // 2]:
        for q in (None, int(rng.integers(0, 19))):
            cl[(k, q)] = {int(c): int(rng.integers(1, 5)) for c in rng.choice(6, size=int(rng.integers(1, 4)), replace=False)}
    post = {k: {int(t): int(rng.integers(1, 6)) for t in rng.choice(V, size=int(rng.integers(1, 4)), replace=False)}
            for k in pick[: len(pick) // 3]}
    st = {"n": n, "hit": hit, "cls": cl, "post": post}
    if with_lam:
        st["lam_em"] = {k: float(rng.uniform(0, 1)) for k in pick[::3]}
    return st


CONFIGS = {
    "learned_em": dict(stats=tables(True), use_em=True, consume=False, recency=0.5, rho=0.5, carry=True, topic=True,
                       beta=0.0, gamma=0.0),
    "learned_counts_consume_beta": dict(stats=tables(False), use_em=False, consume=True, recency=0.0, rho=0.5,
                                        carry=False, topic=False, beta=2.0, gamma=0.0),
    "boost": dict(stats=None, use_em=False, consume=False, recency=0.5, rho=0.3, carry=True, topic=False, beta=0.0,
                  gamma=1.5),
}


def backend(c):
    return types.SimpleNamespace(END=END, ent=ent, content=content, cls=cls, pron=PRON, qmark=QM, colon=COLON,
                                 topic=c["topic"], carry=c["carry"], recency=c["recency"], rho=c["rho"],
                                 gamma=c["gamma"], consume=c["consume"], stats=c["stats"], lam_a=0.1, lam_b=4.0,
                                 n_cls=6, post_k=5.0, beta=c["beta"], use_em=c["use_em"])


def keyed(d):
    return [[list(k), v] for k, v in d.items()]


out = {"source": "q-lm-arch v6/state.py _StS (unchanged) on synthetic data; seed 20261207", "vocab": V, "end": END,
       "slot_of": cls.tolist(), "value": content.tolist(), "addressable": ent.tolist(), "n_classes": 6,
       "lam_a": 0.1, "lam_b": 4.0, "post_k": 5.0, "configs": {}}
for name, c in CONFIGS.items():
    be = backend(c)
    runs = []
    for d in docs:
        s = S._StS(be, Inner())
        steps = []
        for t in d:
            focus = s._focus(s.cur)
            step = {"tok": t, "focus": [int(x) for x in focus], "cond": s.prev_q,
                    "out": [float(x) for x in np.asarray(s.next_log_probs())]}
            if t == END:
                toks = list(s.cur)
                write = bool(toks) and QM not in toks
                step["commit"] = {"subject": s._subject(toks) if write else None, "write": write,
                                  "carry": [int(x) for x in s._focus(toks)]}
            s.push_unscored(t)
            steps.append(step)
        state = sorted([int(e), sorted([int(k), int(w), int(tw)] for k, (w, tw) in sl.items())] for e, sl in s.state.items())
        runs.append({"steps": steps, "state": state})
    st = c["stats"]
    tab = None if st is None else {
        "n": keyed(st["n"]), "hit": keyed(st["hit"]), "lam": keyed(st.get("lam_em", {})) if c["use_em"] else [],
        "classes": [[list(k), q, [[int(a), b] for a, b in v.items()]] for (k, q), v in st["cls"].items()],
        "post": [[list(k), [[int(a), b] for a, b in v.items()]] for k, v in st["post"].items()]}
    out["configs"][name] = {"recency": c["recency"], "rho": c["rho"], "carry": c["carry"], "consume": c["consume"],
                            "beta": c["beta"], "gamma": c["gamma"], "tables": tab, "runs": runs}
print(json.dumps(out))
