"""Compare native nr7-em responses with the research backend.

QLM_NR7_NATIVE points to the frozen template-bearing checkpoint.
QLM_SECTIONS points to the ov-st-mix4em fixture from make sections.
Separate diagnostics compare gates, quantity states, derivations and
status calculations. None of their outputs enter the composition.

Documents (none from GSM8K, SVAMP or bAbI):
  (a) items of runs/explore/arch045-numC-dev.jsonl (the selector's own dev split) as
      "question : ... ?" / "answer : N" lines;
  (b) arithmetic documents generated here in the qlm-bench exact-arithmetic format
      ("Question: What is A plus B?" / "Answer: N", and "(a o b) o c"), with this script's seed;
  (c) documents of runs/explore/arch044-yn.txt (the Boolean read's yes/no corpus).

Checks: at every position the full next-token distribution (max |diff|, identical support);
frames, records and P(value) at every read; the gates on every table key; greedy answers;
timings (medians; the machine is shared, so they are noisy) and table memory.

    Run make sections-nr7, make sections and make parity-arch with ARCH set.
"""
import argparse, hashlib, json, math, os, random, statistics, sys, time
from fractions import Fraction

import numpy as np
import qlm
from qlm.transitional import QuantityState, derive  # the test-only route (TEST_ONLY), never the top level

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(HERE, "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
sys.path.insert(0, os.path.join(HERE, "..", "research"))
os.chdir(A)
import lamdev as LD  # noqa: E402
import numop  # noqa: E402
import numread as NR  # noqa: E402
import boolread as BR  # noqa: E402
import openvocab as O  # noqa: E402
from numop_policy import numop_policy  # noqa: E402
from arch_gates import bool_key, load_gate, num_key  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="docs/tables/explore/candidates/nr7-em.json")
ap.add_argument("--n-num", type=int, default=50)
ap.add_argument("--n-arith", type=int, default=30)
ap.add_argument("--n-yn", type=int, default=30)
ap.add_argument("--n-bulk", type=int, default=1600)
ap.add_argument("--seed", type=int, default=7121)
ap.add_argument("--out", default=None)
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


t0 = time.time()
be = LD.load(args.spec)
print(f"reference backend loaded in {time.time() - t0:.1f}s", flush=True)
ov = be.inner
BITS = dict(result_bits=4096, work_bits=1 << 16)  # ALU limits (generous: no reference result comes near them)
# the derivation search's applications and work, stated (the numeric read's own: NUMERIC_READ_MAX_EXPANSIONS); a bound
# that binds fails the call, never truncates it
# (work: program execution steps, far above any run here; not the ALU's work_bits, a bit size)
SEARCH = dict(max_expansions=1_000_000, max_work=1 << 40)
OPS = ["ADD", "SUB", "MUL", "DIV"]
CAP = "1000000000"  # |v| ≤ 1e9: the reference's bound on depth ≥ 2 results and on said values

# ---- the engine's data: lexicons, gates, answer table, comparison -----------------------------------
lex = qlm.QuantityLexicon(
    number_words={w: str(Fraction(v)) for w, v in numop.NUMERAL.items()}, max_chars=400, prefixes=["$"],
    scale_after={"%": "1/100", "percent": "1/100"}, sentence_end=[".", "?", "!"], question_end=["?"],
    not_in_question=["half", "double", "twice", "triple"], frame_labels=["question", "q"], label_sep=":", frame_window=200)


vocab = [w for w, _ in sorted(ov.base_index.items(), key=lambda x: x[1])]
assert [ov.base_index[w] for w in vocab] == list(range(len(vocab)))
t0 = time.time()
num_gate = load_gate(be.stats, num_key, 4, vocab, be.lam_a, be.lam_b, be.min_lam)
bool_gate = load_gate(be.bool, bool_key, 3, vocab, be.lam_a, be.lam_b, be.min_lam)
t_gates = time.time() - t0
table = qlm.AnswerTable({k: {a: float(c) for a, c in v.items()} for k, v in be.bool["tab"].items() if k is not None}, smoothing=0.5)
state_be = ov.inner.be if hasattr(ov.inner, "be") else None
probe = ov.session(8).inner
cmp = qlm.Comparison(np.ascontiguousarray(BR._emb()), np.ascontiguousarray(probe.be.content, dtype=bool), tau=0.4, normalize=False)
base_words = {w: int(i) for w, i in ov.base_index.items()}
inv = {i: w for w, i in ov.base_index.items()}

# 1. gates on every table key ----------------------------------------------------------------------
worst = max(abs(num_gate.lam(num_key(k)) - be.lam(k)) for k in be.stats["n"])
worst_b = max(abs(bool_gate.lam(bool_key(k)) - be.lam_bool(k)) for k in be.bool["n"])
check(worst == 0.0 and worst_b == 0.0, f"gates: λ on all {len(be.stats['n']):,} operation-read keys and {len(be.bool['n']):,} "
      f"Boolean-read keys: max |diff| {worst:.1e} / {worst_b:.1e} (tables built in {t_gates:.1f}s)")
report["gates"] = {"keys_num": len(be.stats["n"]), "keys_bool": len(be.bool["n"]), "max_abs_diff": [worst, worst_b],
                   "bytes_rust": [num_gate.nbytes, bool_gate.nbytes], "pool_words": [num_gate.n_words, bool_gate.n_words]}
# lookup time on 20,000 table keys and 20,000 unseen keys (median of per-call times)
keys = list(be.stats["n"])[:20000]
lk_py, lk_rs = [], []
for k in keys + [("zq", w, q) for w, _, q in keys]:
    t0 = time.perf_counter(); be.lam(k); lk_py.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); num_gate.lam(num_key(k)); lk_rs.append(time.perf_counter() - t0)
print(f"  gate tables: Rust {num_gate.nbytes / 1e6:.1f} MB + {bool_gate.nbytes / 1e6:.1f} MB ({num_gate.n_words:,} / "
      f"{bool_gate.n_words:,} pool words); λ lookup median Python {1e6 * statistics.median(lk_py):.2f} µs, Rust "
      f"{1e6 * statistics.median(lk_rs):.2f} µs (incl. building the word key in Python)")
report["gates"]["lookup_us_median"] = [1e6 * statistics.median(lk_py), 1e6 * statistics.median(lk_rs)]

# ---- the composition under test -----------------------------------------------------------------------
T = {k: [] for k in ("read_py", "read_rust", "read_rust_zero", "gate_py", "gate_rust", "status_py", "status_rust", "read_py_step", "native_step")}
D = {"frames": 0, "frame_diff": 0, "reads": 0, "rec_diff": 0, "pv_max": 0.0, "pv_keys_diff": 0, "said_max": 0.0, "said_keys_diff": 0,
     "status": 0, "status_diff": 0}


native = qlm.load(os.environ["QLM_NR7_NATIVE"])
if native.id != "d6a69d3d9467c992fb83962a77631a0d11ec16382ee350483e1370964455cd47":
    raise ValueError("expected the Rust nr7 native parity fixture")


lower = qlm.load(os.environ["QLM_SECTIONS"])
if lower.id != "78009ed99a4f1a9951c78245978e118b6f279cb0db74b7046bfc0aa3bd2b5882":
    raise ValueError("expected the Rust ov-st-mix4em parity fixture")


class SameInput:
    """Isolate the archived numeric computation with Rust's lower rows.

    The independent reference owns its own continuation and mixture.
    Its Boolean status still observes the research session's slot state.
    Nothing from the reference enters the Rust prediction.
    """
    def __init__(self, research):
        self.inner = research.inner
        self.session = lower.composition.session(lower.engine, 4096)

    def next_log_probs(self):
        return self.session.next_log_probs()

    def push_unscored(self, t):
        self.session.push_unscored(int(t))


class Engine:
    """Composed Rust predictions with independent diagnostics."""

    def __init__(self, n):
        self.ov = ov.session(n)
        self.s = native.composition.session(native.engine, n)
        self.words, self.cur, self._read, self._pn = [], None, None, None

    def key(self):
        w = self.words
        return (w[-2] if len(w) > 1 else None, w[-1] if w else None, NR.qtype(w))

    def pnum(self):
        if self._pn is not None and self._pn[0] == len(self.words):
            return self._pn[1]
        a, b = qlm.quantity_frame(self.words, lex)
        fr = [w for w in self.words[a:b] if w != "\n"]
        D["frames"] += 1
        D["frame_diff"] += fr != [w for w in NR.frame(self.words) if w != "\n"]
        text = " ".join(fr)
        t0 = time.perf_counter()
        st = QuantityState(numop.TOK.findall(text.lower()), lex, **BITS)
        out = []
        if st.records:
            doc = numop.Doc(text)
            d = derive(st, numop_policy(doc, be.theta, be.W), ops=OPS, depth=be.depth, beam=be.beam, max_abs=CAP, bound_from=2, **BITS, **SEARCH)
            out = d.said(max_abs=CAP, max_places=0)
        T["read_rust"].append(time.perf_counter() - t0)
        # parity of the parts against the reference, and the reference's timing
        t0 = time.perf_counter()
        doc = numop.Doc(text)
        dist = doc.dist(be.theta, be.W, be.beam, be.depth)[0] if doc.recs else {}
        ref_said = {}
        for v, p in dist.items():
            s = NR.fmt(v)
            if s is not None:
                ref_said[s] = ref_said.get(s, 0.0) + p
        z = sum(ref_said.values())
        ref_said = {s: p / z for s, p in ref_said.items()} if z > 0 else {}
        T["read_py"].append(time.perf_counter() - t0)
        D["reads"] += 1
        recs = st.records
        D["rec_diff"] += len(recs) != len(doc.recs) or any(abs(r[1] - q["v"]) > 1e-9 or (r[2], r[3], r[4]) != (q["s"], q["j"], q["word"])
                                                          for r, q in zip(recs, doc.recs)) or st.question != (doc.qi if doc.sents else None)
        if st.records:
            t0 = time.perf_counter()
            derive(st, lambda level, items: [0.0] * len(items), ops=OPS, depth=be.depth, beam=be.beam, max_abs=CAP, bound_from=2, **BITS, **SEARCH)
            T["read_rust_zero"].append(time.perf_counter() - t0)
            pv = {}
            for _, vf, p in d.values():
                pv[round(vf, 6)] = pv.get(round(vf, 6), 0.0) + p
            keys = set(pv) | set(dist)
            D["pv_keys_diff"] += len(set(pv) ^ set(dist))
            D["pv_max"] = max(D["pv_max"], max(abs(pv.get(k, 0.0) - dist.get(k, 0.0)) for k in keys))
        got = dict(out)
        D["said_keys_diff"] += len(set(got) ^ set(ref_said))
        if got or ref_said:
            D["said_max"] = max(D["said_max"], max(abs(got.get(k, 0.0) - ref_said.get(k, 0.0)) for k in set(got) | set(ref_said)))
        self._pn = (len(self.words), out)
        return out

    def continuing(self):
        if not self.words or self.words[-1] != "-" or self.cur is not None:
            return False
        graph = self.s.graph()
        return bool(graph.attr(graph.nodes_of("token")[-1], "numeric.continues"))

    def read(self):
        if self.cur is not None or self.continuing():
            return 0.0, None
        if self._read is not None and self._read[0] == len(self.words):
            return self._read[1]
        k = self.key()
        t0 = time.perf_counter(); lam = num_gate.lam(num_key(k)); T["gate_rust"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); be.lam(k); T["gate_py"].append(time.perf_counter() - t0)
        r = (lam, self.pnum() if lam >= be.min_lam else None)
        self._read = (len(self.words), r)
        return r

    def answer(self):
        if self.cur is not None:
            return None
        k = self.key()
        lb = bool_gate.lam(bool_key(k))
        if lb < be.min_lam:
            return None
        q = BR.question_ids(self.words, ov.base_index)
        ss = self.ov.inner
        t0 = time.perf_counter(); st = cmp.status(q, ss.state); T["status_rust"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ref = BR.status(ss, q); T["status_py"].append(time.perf_counter() - t0)
        D["status"] += 1
        D["status_diff"] += st != ref
        dist = table.distribution(st) if st is not None else None
        return (lb, dist) if dist else None

    def next_log_probs(self):
        self.read()
        self.answer()
        t0 = time.perf_counter()
        out = self.s.next_log_probs()
        T["native_step"].append(time.perf_counter() - t0)
        return out

    def push_unscored(self, t):
        t = int(t)
        self.s.push_unscored(t)
        if self.cur is None and t == ov.SPELL:
            self.cur = []
        elif self.cur is not None:
            if t == ov.EOW:
                self.words.append("".join(self.cur)); self.cur = None
            else:
                self.cur.append(O.SYMS[t - ov.C0])
        else:
            self.words.append("\n" if t == be.END else inv.get(t, "<unk>"))
        self.ov.push_unscored(t)


# ---- documents -------------------------------------------------------------------------------------
rng = random.Random(args.seed)
num = [json.loads(x) for x in open("runs/explore/arch045-numC-dev.jsonl")]
num = [[f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"] for d in rng.sample(num, args.n_num)]
TASKS = {"2da": (2, "plus"), "2ds": (2, "minus"), "2dm": (2, "times"), "3da": (3, "plus"), "3ds": (3, "minus"),
         "4da": (4, "plus"), "4ds": (4, "minus"), "5da": (5, "plus"), "5ds": (5, "minus"), "1dc": None}


def arith(r, t):  # the qlm-bench exact-arithmetic item format (scripts/make_fresh_arithmetic.py), new draws
    if TASKS[t] is None:
        a, b, c = (r.randrange(10) for _ in range(3))
        o1, o2 = r.choice("+-*"), r.choice("+-*")
        return [f"Question: What is ({a} {o1} {b}) {o2} {c}?", f"Answer: {eval(f'({a} {o1} {b}) {o2} {c}')}"]
    n, w = TASKS[t]
    a, b = r.randrange(10 ** n), r.randrange(10 ** n)
    return [f"Question: What is {a} {w} {b}?", f"Answer: {a + b if w == 'plus' else a - b if w == 'minus' else a * b}"]


ar = random.Random(args.seed + 1)
arith_docs = [arith(ar, t) for _ in range(math.ceil(args.n_arith / len(TASKS))) for t in TASKS][: args.n_arith]
yn = [json.loads(x) for x in open("runs/explore/arch044-yn.txt")]
yn = rng.sample(yn, args.n_yn)


def ids(lines):
    out = []
    for line in lines:
        out += be.encode(line) + [be.END]
    return out


def run(name, docs):
    # Use the same research tolerances as test_compose_nr7. The previous
    # standalone test supplied the reference's own spelling rows to Rust.
    # The composed checkpoint now computes those rows with its f32 copy key.
    worst, worst_spell, nspell, support_diff, pos = 0.0, 0.0, 0, 0, 0
    matched, continuations = 0.0, 0
    rows = hashlib.sha256()
    t_ref, t_eng = [], []
    for lines in docs:
        x = ids(lines)
        r, e = be.session(4096), Engine(4096)
        isolated = be.session(4096)
        isolated.inner = SameInput(r.inner)
        for t in x:
            # the backend's distribution (first call: its full cost; a repeat call costs t_w, the part the backend
            # does not cache), then the read: the reference's read work is its call less t_w (it asks the backend again)
            t0 = time.perf_counter(); r.inner.next_log_probs(); t_in = time.perf_counter() - t0
            t0 = time.perf_counter(); r.inner.next_log_probs(); t_w = time.perf_counter() - t0
            t0 = time.perf_counter(); a = np.asarray(r.next_log_probs()); T["read_py_step"].append(time.perf_counter() - t0 - t_w)
            if e.continuing() != (isolated.cont is not None):
                raise AssertionError(f"{name} position {pos}: sign continuation disagrees")
            continuations += int(isolated.cont is not None)
            isolated_row = np.asarray(isolated.next_log_probs())
            b = e.next_log_probs()
            if not np.allclose(isolated_row, b, atol=1e-9, rtol=0):
                raise AssertionError(f"{name} position {pos}: numeric parity on identical input failed")
            finite = np.isfinite(isolated_row)
            matched = max(matched, float(np.max(np.abs(isolated_row[finite] - b[finite]))))
            t_ref.append(t_in + T["read_py_step"][-1])
            t_eng.append(T["native_step"][-1])
            fa, fb = np.isfinite(a), np.isfinite(b)
            support_diff += int((fa != fb).sum())
            rows.update(np.asarray(b, dtype="<f8").tobytes())
            diff = float(np.abs(a[fa & fb] - b[fa & fb]).max())
            if e.s.spelling:
                worst_spell = max(worst_spell, diff)
                nspell += 1
            else:
                worst = max(worst, diff)
            isolated.push_unscored(t)
            r.push_unscored(t); e.push_unscored(t)
            pos += 1
    agree = correct = 0
    for lines in docs:
        label = lines[-1].split(":", 1)[0].strip()
        prefix = ids(lines[:-1]) + be.encode(label + " :")
        outs = []
        for s in (be.session(4096), Engine(4096)):
            for t in prefix:
                s.next_log_probs(); s.push_unscored(t)
            g = []
            for _ in range(10):
                t = int(np.argmax(s.next_log_probs()))
                g.append(t)
                if t == be.END:
                    break
                s.push_unscored(t)
            outs.append(g)
        agree += outs[0] == outs[1]
        correct += be.decode([t for t in outs[1] if t != be.END]).strip() == lines[-1].split(":", 1)[1].strip()
    if name == "arithmetic" and args.seed == 7121 and args.n_arith == 30:
        check(continuations == 7, "the fixed arithmetic panel exercised all seven sign continuations")
    check(matched < 1e-9, f"{name}: numeric layer, all positions including spelling, max |diff| {matched:.2e}, {continuations} continuations")
    check(support_diff == 0 and worst < 1e-9 and worst_spell < 1e-4,
          f"{name}: {len(docs)} documents, {pos:,} positions: max |diff| word {worst:.1e}, "
          f"spelling {worst_spell:.1e} at {nspell} positions, support differences {support_diff}")
    print(f"{name} native rows sha256 {rows.hexdigest()}", flush=True)
    check(agree == len(docs), f"{name}: greedy answers identical {agree}/{len(docs)} (engine correct {correct}/{len(docs)})")
    report[name] = {"docs": len(docs), "positions": pos, "max_abs_diff": max(worst, worst_spell), "support_diff": support_diff,
                    "word_max_abs_diff": worst, "spelling_max_abs_diff": worst_spell, "spelling_positions": nspell,
                    "native_rows_sha256": rows.hexdigest(), "matched_input_max": matched, "continuations": continuations,
                    "greedy_identical": agree, "greedy_correct": correct,
                    "step_ms_median": [1e3 * statistics.median(t_ref), 1e3 * statistics.median(t_eng)]}


for name, docs in (("numC-dev", num), ("arithmetic", arith_docs), ("yes-no", yn)):
    run(name, docs)

# P(value) and the said values on every item of the selector's dev split and the first train items (no session):
# where exact values and the reference's round(v, 6) keys could part
bulk = [json.loads(x)["text"] for x in open("runs/explore/arch045-numC-dev.jsonl")]
bulk += [json.loads(x)["text"] for x in open("runs/explore/arch045-numC-train.jsonl")][: args.n_bulk]
pv_max = said_max = 0.0
pv_keys = said_keys = n_items = 0
for text in bulk:
    q = "question : " + text
    fr = [w for w in NR.frame([w if w is not None else "\n" for w in be.words(q)]) if w != "\n"]
    text = " ".join(fr)
    st = QuantityState(numop.TOK.findall(text.lower()), lex, **BITS)
    doc = numop.Doc(text)
    if not doc.recs:
        continue
    d = derive(st, numop_policy(doc, be.theta, be.W), ops=OPS, depth=be.depth, beam=be.beam, max_abs=CAP, bound_from=2, **BITS, **SEARCH)
    dist = doc.dist(be.theta, be.W, be.beam, be.depth)[0]
    n_items += len(d)
    pv = {}
    for _, vf, p in d.values():
        pv[round(vf, 6)] = pv.get(round(vf, 6), 0.0) + p
    pv_keys += len(set(pv) ^ set(dist))
    pv_max = max(pv_max, max(abs(pv.get(k, 0.0) - dist.get(k, 0.0)) for k in set(pv) | set(dist)))
    ref = {}
    for v, p in dist.items():
        if NR.fmt(v) is not None:
            ref[NR.fmt(v)] = ref.get(NR.fmt(v), 0.0) + p
    z = sum(ref.values())
    ref = {k: p / z for k, p in ref.items()} if z > 0 else {}
    got = dict(d.said(max_abs=CAP, max_places=0))
    said_keys += len(set(got) ^ set(ref))
    if got or ref:
        said_max = max(said_max, max(abs(got.get(k, 0.0) - ref.get(k, 0.0)) for k in set(got) | set(ref)))
check(pv_max < 1e-12 and said_max < 1e-12, f"derivations on {len(bulk):,} selector items ({n_items:,} derivations): P(value) max |diff| {pv_max:.1e}, "
      f"values differing {pv_keys}; said values max |diff| {said_max:.1e}, differing {said_keys}")
report["bulk"] = {"items": len(bulk), "derivations": n_items, "pv_max": pv_max, "pv_keys_diff": pv_keys, "said_max": said_max, "said_keys_diff": said_keys}

check(D["frame_diff"] == 0, f"frames: {D['frames']:,} engine frames equal numread.frame")
check(D["rec_diff"] == 0, f"quantity state: records, sentences and question equal numop.parse at all {D['reads']:,} reads")
check(D["pv_max"] < 1e-12, f"P(value) (exact values, keyed by round(v, 6) for comparison): max |diff| {D['pv_max']:.1e}; "
      f"keys differing {D['pv_keys_diff']}")
check(D["said_max"] < 1e-12 and D["said_keys_diff"] == 0, f"said values (integers only, |v| ≤ 1e9): max |diff| {D['said_max']:.1e}; keys differing {D['said_keys_diff']}")
check(D["status_diff"] == 0, f"Boolean read: comparison status equal boolread.status at all {D['status']:,} gated reads")
report["parts"] = D


def med(k):
    return 1e6 * statistics.median(T[k]) if T[k] else float("nan")


report["timing_us_median"] = {k: med(k) for k in T}
print(f"  timings (median µs; shared machine, noisy): P(value) read Python {med('read_py'):.0f} | engine with the Python numop policy "
      f"{med('read_rust'):.0f} | engine with a zero policy {med('read_rust_zero'):.0f}; gate λ Python {med('gate_py'):.2f} | "
      f"Rust {med('gate_rust'):.2f}; status Python {med('status_py'):.1f} | Rust {med('status_rust'):.1f} (state read in place); "
      f"native composed step {med('native_step'):.0f} µs")
for name in ("numC-dev", "arithmetic", "yes-no"):
    print(f"  {name}: whole step median ms: reference {report[name]['step_ms_median'][0]:.2f}, engine composition {report[name]['step_ms_median'][1]:.2f}")
if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAILED: " + "; ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
