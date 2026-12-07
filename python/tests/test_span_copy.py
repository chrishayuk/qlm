"""The span copy channel (qlm.SpanCopySession) on the real engine candidate, against the
research implementation q-lm-arch v6/eptr_backend.py (spec ekv-zs-sharp-h2g2: two reads, ρ 0.5,
sharpness gate, prefix excluded, zero-sum, γ 2) and its parity fixtures
(docs/tables/explore/port-fixtures-2026-12-07.json, arm `read`):

1. fixtures: engine story session -> SpanCopySession reproduces the `read` arm (top-20 ids and
   log-probs, realised token, to 1e-4);
2. every position of the held-out documents: full distributions against the research backend;
3. greedy continuations of the fixture documents;
4. held-out TinyStories bits on the first N dev stories, and throughput, both paths.

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_span_copy.py [--stories 40]
"""
import argparse, hashlib, json, os, sys, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
from eptr_backend import EptrBackend  # noqa: E402
import port_fixtures  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="docs/tables/explore/candidates/ekv-zs-sharp-h2g2.json")
ap.add_argument("--fixtures", default="docs/tables/explore/port-fixtures-2026-12-07.json")
ap.add_argument("--stories", type=int, default=40)
ap.add_argument("--greedy", type=int, default=30)
ap.add_argument("--out", default=None)
ap.add_argument("--later-reads", default="renormalised", choices=["renormalised", "scaled"],
                help="renormalised is the reference (parity); scaled is the continuous mode, measured against it")
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


py = EptrBackend(args.spec)
base = py.inner
END, V = base.END, base.n_vocab
assert not (py.topk or py.names_not_values or py.resolve)
query = np.array([w != base.unk and w < END for w in range(V)])
skip = np.zeros(V, bool); skip[[py.dot, base.unk]] = True


later = args.later_reads


class RustRead:
    """The composition under test: the engine's story session, then the span copy channel."""

    def __init__(self, max_tokens, later_reads=None):
        later_reads = later_reads or later
        self.s = base.session(max_tokens)
        self.c = qlm.SpanCopySession(py.sal, query, skip, END, max_tokens, hops=py.hops, rho=py.rho, recency=py.recency,
                                     gate=py.k1_gate if py.sharp else None, gamma=py.gamma, gamma_hi=py.gamma_hi,
                                     exclude_prefix=py.kv, carry=py.carry, apply="zerosum" if py.zerosum else "loglinear",
                                     later_reads=later_reads if py.sharp else None)

    def next_log_probs(self):
        return self.c.next_log_probs(np.asarray(self.s.next_log_probs()))

    def push_unscored(self, t):
        self.s.push_unscored(int(t)); self.c.push(int(t))

    def push(self, t):
        lp = float(self.next_log_probs()[t]); self.push_unscored(t); return lp


fx = json.load(open(args.fixtures))
texts = port_fixtures.docs()
check([hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts] == fx["documents_sha256"], "fixture documents")
# the fixture predates the gamma_hi field of the id (ARCH-030); with gamma_hi None the mechanism is the same
check(fx["arms"]["read"]["checkpoint_id"] == py.checkpoint_id.replace(",gamma_hi=None", ""), "fixture arm read is this backend")
rows = fx["arms"]["read"]["rows"]
worst, ids_ok = 0.0, True
for r in rows:
    ids = base.encode(texts[r["doc"]])
    s = RustRead(len(ids) + 2)
    for t in ids[:r["pos"]]:
        s.push_unscored(t)
    lp = np.asarray(s.next_log_probs())
    ids_ok &= np.argsort(-lp)[:20].tolist() == r["top_ids"]
    worst = max(worst, float(np.abs(lp[r["top_ids"]] - r["top_lp"]).max()), abs(float(lp[r["next"]]) - r["lp_next"]))
check(worst < 1e-4 and ids_ok, f"fixture arm read: {len(rows)} rows, top-20 ids equal {ids_ok}, max |diff| {worst:.2e}")
report["fixture_read"] = {"rows": len(rows), "top_ids_equal": bool(ids_ok), "max_abs_diff": worst}

stories = port_fixtures.docs(args.stories)
worst = 0.0; changed = npos = 0
for t in stories[:10]:
    ids = base.encode(t)
    a, b = py.session(len(ids) + 2), RustRead(len(ids) + 2)
    for x in ids:
        pa, pb = np.asarray(a.next_log_probs()), b.next_log_probs()
        worst = max(worst, float(np.abs(pa - pb).max()))
        changed += b.c.scores() is not None; npos += 1
        a.push_unscored(x); b.push_unscored(x)
check(worst < 1e-9, f"full distributions at {npos} positions of 10 held-out stories ({changed} read): max |diff| {worst:.2e}")
report["full_positions"] = {"positions": npos, "read": changed, "max_abs_diff": worst}

agree = 0
for d, t in enumerate(texts):
    ids = base.encode(t)[:20]
    outs = []
    for mk in (lambda: py.session(len(ids) + args.greedy + 2), lambda: RustRead(len(ids) + args.greedy + 2)):
        s = mk()
        for x in ids:
            s.push_unscored(x)
        o = []
        for _ in range(args.greedy):
            x = int(np.argmax(s.next_log_probs())); o.append(x); s.push_unscored(x)
        outs.append(o)
    agree += outs[0] == outs[1]
check(agree == len(texts), f"greedy continuations ({args.greedy} tokens) identical on {agree}/{len(texts)} documents")
report["greedy_identical"] = f"{agree}/{len(texts)}"

res = {}
for name, mk in (("python", lambda n: py.session(n)), ("rust", RustRead), ("engine", lambda n: base.session(n))):
    tot, n, t0 = 0.0, 0, time.time()
    for t in stories:
        ids = base.encode(t); s = mk(len(ids) + 2)
        for x in ids:
            tot += s.push(x); n += 1
    dt = time.time() - t0
    res[name] = {"bits_per_token": -tot / n / np.log(2), "tokens": n, "tok_s": n / dt}
    print(f"    {name}: {res[name]['bits_per_token']:.6f} bits/token over {n} tokens, {n / dt:.0f} tok/s", flush=True)
check(abs(res["python"]["bits_per_token"] - res["rust"]["bits_per_token"]) < 1e-6,
      f"held-out bits on {args.stories} dev stories: python {res['python']['bits_per_token']:.6f}, rust {res['rust']['bits_per_token']:.6f}")
report["heldout"] = res

# The full scoring candidate (arm `stack`, stack5-h2g2): engine -> span copy -> KN5 memory
# (log-linear w 0.3) -> entity consistency. The first three are engine primitives; the entity
# terms (a log-linear term on the research's name mask, split by whether the word is already in
# the document) are applied here in numpy, as the caller's own term: the name mask is an entity
# heuristic that stays in the research layer.
from entcons import EntBackend  # noqa: E402
ent = EntBackend("docs/tables/explore/candidates/stack5-h2g2.json")
mix = json.load(open(ent.inner.path if os.path.isabs(ent.inner.path) else os.path.join(A, ent.inner.path)))
toks = []
for line in open(os.path.join(A, "data/ts/train.txt")):
    toks.extend(base.encode(line.strip().lower())); toks.append(END)
mem = qlm.ExactMemory(np.array(toks, np.int64), V, order=5, discount=0.75, floor=0.01)


class RustStack(RustRead):
    def __init__(self, max_tokens):
        super().__init__(max_tokens)
        self.ctx, self.seen, self.sents = [END], np.zeros(V, bool), 0

    def next_log_probs(self):
        lp = mem.mix_log_linear(super().next_log_probs(), self.ctx[-4:], float(mix["w"]))
        if self.sents == 0:
            return lp
        out = lp + ent.gn * (ent.names[:V] & ~self.seen) + ent.go * (ent.names[:V] & self.seen)
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push_unscored(self, t):
        super().push_unscored(t); t = int(t)
        self.ctx = (self.ctx + [t])[-6:]; self.seen[t] = True; self.sents += t == END


rows = fx["arms"]["stack"]["rows"]
worst, ids_ok = 0.0, True
for r in rows:
    ids = base.encode(texts[r["doc"]])
    s = RustStack(len(ids) + 2)
    for t in ids[:r["pos"]]:
        s.push_unscored(t)
    lp = np.asarray(s.next_log_probs())
    ids_ok &= np.argsort(-lp)[:20].tolist() == r["top_ids"]
    worst = max(worst, float(np.abs(lp[r["top_ids"]] - r["top_lp"]).max()), abs(float(lp[r["next"]]) - r["lp_next"]))
check(worst < 1e-4 and ids_ok, f"fixture arm stack (engine -> span copy -> KN5 -> entity terms): {len(rows)} rows, top-20 ids equal {ids_ok}, max |diff| {worst:.2e}")
report["fixture_stack"] = {"rows": len(rows), "top_ids_equal": bool(ids_ok), "max_abs_diff": worst}
tot = {"python": 0.0, "rust": 0.0}; n = 0
for t in stories[:10]:
    ids = base.encode(t)
    for name, mk in (("python", lambda m: ent.session(m)), ("rust", RustStack)):
        s = mk(len(ids) + 2)
        for x in ids:
            tot[name] += s.push(x)
    n += len(ids)
bits = {k: -v / n / np.log(2) for k, v in tot.items()}
check(abs(bits["python"] - bits["rust"]) < 1e-9, f"stack held-out bits on 10 stories: python {bits['python']:.6f}, rust {bits['rust']:.6f}")
report["stack_heldout_bits_10"] = bits

# The resolved gate cliff: later reads scaled by the first read's mass (continuous in the gate)
# against the reference's renormalised later reads, on the same held-out stories.
diff = {"positions": 0, "changed": 0, "residue_positions": 0, "max_abs_diff": 0.0}
# "threshold": the reference with the gate's rounding residue treated as 0 (no read at all at a
# gate in (0, 1e-12)), computed from the reference's own outputs: at gate 0 nothing is read and
# the distribution is the input's.
lps = {"renormalised": 0.0, "scaled": 0.0, "threshold": 0.0}
for t in stories:
    ids = base.encode(t)
    a, b = RustRead(len(ids) + 2, "renormalised"), RustRead(len(ids) + 2, "scaled")
    for x in ids:
        lp = np.asarray(a.s.next_log_probs())
        pa, pb = a.c.next_log_probs(lp), b.c.next_log_probs(lp)
        d = float(np.abs(pa - pb).max())
        sc = a.c.scores()
        diff["positions"] += 1; diff["changed"] += d > 1e-12; diff["max_abs_diff"] = max(diff["max_abs_diff"], d)
        residue = sc is not None and 0.0 < sc[1] < 1e-12
        diff["residue_positions"] += residue
        lps["renormalised"] += float(pa[x]); lps["scaled"] += float(pb[x])
        lps["threshold"] += float(lp[x] if residue else pa[x])
        a.push_unscored(x); b.push_unscored(x)
diff["bits_per_token"] = {k: -v / diff["positions"] / np.log(2) for k, v in lps.items()}
print(f"    later reads scaled vs renormalised, {args.stories} stories: {diff['changed']}/{diff['positions']} positions change "
      f"(max |diff| {diff['max_abs_diff']:.3e}; {diff['residue_positions']} at a gate residue in (0, 1e-12)); bits "
      f"{diff['bits_per_token']['renormalised']:.6f} -> {diff['bits_per_token']['scaled']:.6f} "
      f"(threshold at 1e-12 alone: {diff['bits_per_token']['threshold']:.6f})", flush=True)
report["later_reads_scaled_vs_reference"] = diff

# the channel alone: per-token cost at the end of a long story
ids = base.encode(max(stories, key=len))
s = RustRead(len(ids) + 2); p = py.session(len(ids) + 2)
for x in ids:
    s.c.push(int(x)); p._advance(x)
lp = np.asarray(base.session(4).next_log_probs())
t0 = time.time(); [s.c.next_log_probs(lp) for _ in range(300)]; t_rs = (time.time() - t0) / 300
p.inner = type("I", (), {"next_log_probs": lambda self: lp})()
t0 = time.time(); [p.next_log_probs() for _ in range(300)]; t_py = (time.time() - t0) / 300
report["channel_us"] = {"python": t_py * 1e6, "rust": t_rs * 1e6, "spans": len(s.c.spans)}
print(f"    channel alone after {len(s.c.spans)} sentences: python {t_py * 1e6:.0f} us, rust {t_rs * 1e6:.0f} us per token")

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
