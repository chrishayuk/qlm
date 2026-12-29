"""The exact-context memory (qlm.learn.ExactMemory) and the log-linear mixture (qlm.transitional.mix_log_linear) on
the real tables and the real engine candidate, against the research implementation in q-lm-arch
(v6/ngram5.py, v6/ngram.py NgramMixBackend, spec kn5ll-w0.3) and its parity fixtures
(docs/tables/explore/port-fixtures-2026-12-07.json, arms `engine` and `kn5`):

1. tables: ExactMemory built in Rust from the training text (encoded as the reference does)
   equals the reference's table file row for row;
2. distributions: ExactMemory.dist against NGram5.dist on random histories (max abs diff);
3. fixtures: engine story session + ExactMemory.mix_log_linear(w 0.3) reproduces the `kn5` arm
   (top-20 ids, their log-probs and the realised token's, to 1e-4); the `engine` arm checks the
   engine below it;
4. behaviour: greedy continuations of the fixture documents, Rust composition against the
   research backend;
5. benchmark slice: held-out TinyStories bits per token on the first N dev stories, both paths;
6. throughput (tokens/s, scoring) and memory (bytes of the tables) of both paths.

Needs the engine built into the running interpreter (make build) and a q-lm-arch checkout with
its data, tables and candidate checkpoints:

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_exact_memory.py [--stories 40]
"""
import argparse, json, os, sys, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
from engine_candidate import CandidateBackend  # noqa: E402
from ngram import NgramMixBackend  # noqa: E402
from ngram5 import NGram5  # noqa: E402
import port_fixtures  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="docs/tables/explore/candidates/kn5ll-w0.3.json")
ap.add_argument("--fixtures", default="docs/tables/explore/port-fixtures-2026-12-07.json")
ap.add_argument("--stories", type=int, default=40)
ap.add_argument("--histories", type=int, default=1000)
ap.add_argument("--greedy", type=int, default=30)
ap.add_argument("--out", default=None, help="write the measurements as JSON")
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


spec = json.load(open(args.spec))
base = CandidateBackend(spec["base_spec"])
END, V = base.END, base.n_vocab
W = float(spec["w"])
assert spec.get("loglin") and spec.get("order") == 5 and "w_unseen" not in spec and not spec.get("keep_copy")

# 1. tables
t0 = time.time()
toks = []
for line in open(os.path.join(A, "data/ts/train.txt")):
    toks.extend(base.encode(line.strip().lower()))
    toks.append(END)
toks = np.array(toks, np.int64)
t_enc = time.time() - t0
t0 = time.time()
mem = qlm.learn.ExactMemory(toks, V, order=5, discount=0.75, floor=0.01)
t_build = time.time() - t0
z = np.load(spec["ngram"])
same = int(z["V"]) == V
for k, (c, w, n) in enumerate(mem.tables(), 1):
    same &= np.array_equal(c.astype(np.int64), z[f"c{k}"]) and np.array_equal(w, z[f"w{k}"]) and np.array_equal(n, z[f"n{k}"])
check(same, f"tables built in Rust from {len(toks)} tokens equal {spec['ngram']} (rows {mem.rows}; build {t_build:.1f}s, encode {t_enc:.1f}s)")
report["tables"] = {"tokens": int(len(toks)), "rows": mem.rows, "build_s": round(t_build, 2), "equal": bool(same)}

# 2. distributions on random histories
ref = NGram5(spec["ngram"])
rng = np.random.default_rng(7)
worst = 0.0
for _ in range(args.histories):
    i = int(rng.integers(0, len(toks) - 6)); L = int(rng.integers(0, 7))
    h = toks[i:i + L].tolist() if rng.random() < 0.8 else rng.integers(0, V, size=L).tolist()
    p = mem.dist(h)
    worst = max(worst, float(np.abs(p - ref.dist(h)).max()))
check(worst < 1e-12, f"dist vs NGram5.dist on {args.histories} histories: max |diff| {worst:.2e}")
report["dist_max_abs_diff"] = worst


# 3. fixtures
class RustMix:
    """The composition under test: the engine's story session, then the exact memory, log-linear."""

    def __init__(self, max_tokens):
        self.s, self.ctx = base.session(max_tokens), [END]

    def next_log_probs(self):
        return mem.mix_log_linear(self.s.next_log_probs(), self.ctx[-4:], W)

    def push(self, t):
        lp = float(self.next_log_probs()[t]); self.push_unscored(t); return lp

    def push_unscored(self, t):
        self.s.push_unscored(int(t)); self.ctx.append(int(t)); self.ctx = self.ctx[-6:]


fx = json.load(open(args.fixtures))
texts = port_fixtures.docs()
import hashlib  # noqa: E402
check([hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts] == fx["documents_sha256"], "fixture documents")
for arm, mk in (("engine", lambda n: base.session(n)), ("kn5", RustMix)):
    rows = [r for r in fx["arms"][arm]["rows"]]
    worst, ids_ok = 0.0, True
    for r in rows:
        ids = base.encode(texts[r["doc"]])
        s = mk(len(ids) + 2)
        for t in ids[:r["pos"]]:
            s.push_unscored(t)
        lp = np.asarray(s.next_log_probs())
        top = np.argsort(-lp)[:20]
        ids_ok &= top.tolist() == r["top_ids"]
        worst = max(worst, float(np.abs(lp[r["top_ids"]] - r["top_lp"]).max()), abs(float(lp[r["next"]]) - r["lp_next"]))
    check(worst < 1e-4 and ids_ok, f"fixture arm {arm}: {len(rows)} rows, top-20 ids equal {ids_ok}, max |diff| {worst:.2e}")
    report[f"fixture_{arm}"] = {"rows": len(rows), "top_ids_equal": bool(ids_ok), "max_abs_diff": worst}

# 4. behaviour: greedy continuations
py = NgramMixBackend(args.spec)
agree = 0
for d, t in enumerate(texts):
    ids = base.encode(t)[:20]
    outs = []
    for mk in (lambda: py.session(len(ids) + args.greedy + 2), lambda: RustMix(len(ids) + args.greedy + 2)):
        s = mk()
        for x in ids:
            s.push_unscored(x)
        o = []
        for _ in range(args.greedy):
            x = int(np.argmax(s.next_log_probs())); o.append(x); s.push_unscored(x)
        outs.append(o)
    agree += outs[0] == outs[1]
    if d == 0:
        print("    greedy:", base.decode(ids), "|", base.decode(outs[1]))
check(agree == len(texts), f"greedy continuations ({args.greedy} tokens) identical on {agree}/{len(texts)} documents")
report["greedy_identical"] = f"{agree}/{len(texts)}"

# 5-6. held-out bits and throughput
stories = port_fixtures.docs(args.stories)
res = {}
for name, mk in (("python", lambda n: py.session(n)), ("rust", RustMix), ("engine", lambda n: base.session(n))):
    tot, n, t0 = 0.0, 0, time.time()
    for t in stories:
        ids = base.encode(t)
        s = mk(len(ids) + 2)
        for x in ids:
            tot += s.push(x); n += 1
    dt = time.time() - t0
    res[name] = {"bits_per_token": -tot / n / np.log(2), "tokens": n, "tok_s": n / dt}
    print(f"    {name}: {res[name]['bits_per_token']:.6f} bits/token over {n} tokens, {n / dt:.0f} tok/s", flush=True)
check(abs(res["python"]["bits_per_token"] - res["rust"]["bits_per_token"]) < 1e-6,
      f"held-out bits on {args.stories} dev stories: python {res['python']['bits_per_token']:.6f}, rust {res['rust']['bits_per_token']:.6f}")
report["heldout"] = res

# dist alone
hs = [toks[i:i + 4].tolist() for i in rng.integers(0, len(toks) - 5, size=2000)]
t0 = time.time(); [ref.dist(h) for h in hs]; t_py = time.time() - t0
t0 = time.time(); [mem.dist(h) for h in hs]; t_rs = time.time() - t0
report["dist_calls_s"] = {"python": len(hs) / t_py, "rust": len(hs) / t_rs}
print(f"    dist: python {len(hs) / t_py:.0f}/s, rust {len(hs) / t_rs:.0f}/s")
py_bytes = sum(ref.r[k][i].nbytes for k in ref.r for i in range(3)) + ref.p1.nbytes
report["bytes"] = {"python": int(py_bytes), "rust": int(mem.nbytes)}
print(f"    table bytes: python {py_bytes / 1e6:.1f} MB (int64 keys and next, float64 counts), rust {mem.nbytes / 1e6:.1f} MB")

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
