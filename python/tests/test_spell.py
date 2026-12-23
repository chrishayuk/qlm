"""The open vocabulary (qlm.SpellVocab, qlm.CharNgram, qlm.SpellSession) on the real engine
candidate and the real character n-gram, against the research implementation q-lm-arch
v6/openvocab.py (spec ov-engine: λ 0.9, half 1e9, β 40, order 5, max_len 24, skip 1000):

1. tables: the character n-gram counted in Rust from the training text's rare tail equals the
   reference's table file; conditionals on random prefixes;
2. every position of held-out documents (TinyStories stories with out-of-vocabulary words, and
   texts with invented names): full distributions over the extended vocabulary;
3. greedy spellings after SPELL of every repeated out-of-vocabulary word;
4. open-vocabulary bits per base token, throughput and table memory.

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_spell.py [--stories 60]
"""
import argparse, collections, json, os, sys, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
import openvocab as O  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="docs/tables/explore/candidates/ov-engine.json")
ap.add_argument("--stories", type=int, default=60)
ap.add_argument("--out", default=None)
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


be = O.OVBackend(args.spec)
base = be.inner
voc = qlm.SpellVocab(be.V, be.unk, O.SYMS, len(O.CHARS))
assert voc.n_vocab == be.n_vocab and voc.spell_id == be.SPELL and voc.first_char_id == be.C0

# 1. tables
freq = collections.Counter()
for line in open(os.path.join(A, "data/ts/train.txt")):
    freq.update(w for w in line.lower().split() if w != "<unk>" and w.isalnum())
words = [w for w, _ in freq.most_common()[be.skip:]]
t0 = time.time(); ng = qlm.CharNgram.count(words, be.order, voc); t_count = time.time() - t0
ref = be.ng
got = ng.tables()
same = set(got) == set(ref) and all(np.array_equal(got[k], ref[k]) for k in ref)
check(same, f"character n-gram counted in Rust from {len(words)} word types equals the reference's tables ({len(ref)} contexts; {t_count * 1e3:.0f} ms)")
ng_file = qlm.CharNgram.from_tables(be.order, voc, {k: np.asarray(v, np.float64) for k, v in ref.items()})
rng = np.random.default_rng(3)
worst = 0.0
for _ in range(2000):
    w = words[int(rng.integers(0, len(words)))]
    pre = w[: int(rng.integers(0, len(w) + 1))]
    worst = max(worst, float(np.abs(ng.cond(pre) - be.ngram_cond(pre)).max()), float(np.abs(ng_file.cond(pre) - be.ngram_cond(pre)).max()))
check(worst < 1e-15, f"conditionals on 2,000 prefixes (counted and loaded tables): max |diff| {worst:.1e}")
report["ngram"] = {"contexts": len(ref), "word_types": len(words), "equal": bool(same), "cond_max_abs_diff": worst,
                   "bytes_rust": ng.nbytes, "bytes_python_counts": int(sum(v.nbytes for v in ref.values()))}


class RustSpell:
    """The composition under test: the engine's story session below qlm.SpellSession."""

    def __init__(self, max_tokens):
        self.s = base.session(max_tokens)
        self.o = qlm.SpellSession(voc, ng, lam=be.lam, half=be.half, beta=be.beta, max_len=be.max_len, max_tokens=max_tokens)

    def next_log_probs(self):
        return self.o.next_log_probs(None if self.o.spelling else np.asarray(self.s.next_log_probs()))

    def push_unscored(self, t):
        t = int(t)  # the base distribution is needed only at SPELL (the query), if not already read here
        b = self.o.push(t, np.asarray(self.s.next_log_probs()) if t == voc.spell_id and not self.o.spelling else None)
        if b is not None:
            self.s.push_unscored(b)

    def push(self, t):
        lp = float(self.next_log_probs()[t]); self.push_unscored(t); return lp


lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s_, line) in enumerate(zip(sid, lines)):
    st.setdefault(s_, []).append((i, line))
held = [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000]
with_oov = [t for t in held if be.SPELL in be.encode(t)][: args.stories]
invented = ["Zorblat met Ezra at 7. Zorblat smiled at Ezra. Then Zorblat and Ezra ate 12 plums with Quillon.",
            "In 1999, Ezra paid 3 dollars for 12 eggs. Ezra gave the eggs to Mirabel. Mirabel thanked Ezra."]
texts = invented + with_oov

# 2. full distributions
worst, npos, nspell = 0.0, 0, 0
for t in texts:
    ids = be.encode(t)
    a, b = be.session(len(ids) + 2), RustSpell(len(ids) + 2)
    for x in ids:
        pa, pb = np.asarray(a.next_log_probs()), b.next_log_probs()
        fa, fb = np.isfinite(pa), np.isfinite(pb)
        if not np.array_equal(fa, fb):
            worst = np.inf
        else:
            worst = max(worst, float(np.abs(pa[fa] - pb[fb]).max()))
        npos += 1; nspell += b.o.spelling
        a.push_unscored(x); b.push_unscored(x)
check(worst < 1e-4, f"full distributions at {npos} positions of {len(texts)} documents ({nspell} in spelling mode): max |diff| {worst:.2e}")
report["full"] = {"documents": len(texts), "positions": npos, "spelling_positions": nspell, "max_abs_diff": worst}

# 3. greedy spellings of repeated out-of-vocabulary words (the copy memory's job)
agree = n = 0
for t in texts:
    ids = be.encode(t)
    seen = set()
    for i, x in enumerate(ids):
        if x != be.SPELL:
            continue
        j = ids.index(be.EOW, i); w = tuple(ids[i + 1:j])
        if w in seen:
            outs = []
            for mk in (lambda: be.session(len(ids) + 40), lambda: RustSpell(len(ids) + 40)):
                s = mk()
                for y in ids[:i + 1]:
                    s.push_unscored(y)
                o = []
                for _ in range(be.max_len + 1):
                    y = int(np.argmax(s.next_log_probs())); o.append(y); s.push_unscored(y)
                    if y == be.EOW:
                        break
                outs.append(o)
            agree += outs[0] == outs[1]; n += 1
            if n <= 3:
                print(f"    greedy spelling of {voc.spelled_words(list(ids[i:j + 1]))[0]!r}: {voc.spelled_words([be.SPELL] + outs[1])}")
        seen.add(w)
check(n > 0 and agree == n, f"greedy spellings of repeated OOV words identical on {agree}/{n}")
report["greedy_spellings"] = f"{agree}/{n}"

# 4. bits per base token and throughput
res = {}
for name, mk in (("python", lambda m: be.session(m)), ("rust", RustSpell)):
    tot, nb, ne, t0 = 0.0, 0, 0, time.time()
    for t in texts:
        ids = be.encode(t); s = mk(len(ids) + 2)
        for x in ids:
            tot += s.push(x); ne += 1
        nb += len(base.encode(t))
    dt = time.time() - t0
    res[name] = {"bits_per_base_token": -tot / nb / np.log(2), "ids": ne, "ids_s": ne / dt}
    print(f"    {name}: {res[name]['bits_per_base_token']:.6f} bits/base token, {ne / dt:.0f} ids/s", flush=True)
check(abs(res["python"]["bits_per_base_token"] - res["rust"]["bits_per_base_token"]) < 1e-6,
      f"open-vocabulary bits: python {res['python']['bits_per_base_token']:.6f}, rust {res['rust']['bits_per_base_token']:.6f}")
report["bits"] = res

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
