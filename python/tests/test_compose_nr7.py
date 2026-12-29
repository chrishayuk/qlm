"""The native composition of the frozen candidate nr7-em (qlm.transitional.Composition with the computation
reads above the open vocabulary) against the research stack q-lm-arch v6/numread.py (with
v6/boolread.py) over ov-st-mix4em, loaded by lamdev.load, unchanged.

The native composition comes from QLM_NR7_NATIVE. Check it against the
research configuration and run its checkpoint scorer on the independently
loaded base. No Python scorer can be passed to the engine. Independent documents only:
  (a) the first N items of runs/explore/arch045-numC-dev.jsonl ("question : ..." / "answer : N");
  (b) the first N items of qlm-bench's fresh arithmetic set (arithmetic-s20261207.jsonl, generated
      for the engine's checks; sealed by the benchmark track): the context, then the greedy answer.
      A parity input only (nothing is fitted or selected on it), pinned by sha256 and looked up
      by frozen_refs.fresh_arithmetic ($QLM_FRESH_ARITH, $QLM_BENCH_ARTIFACTS/sealed/..., or the
      old qlm-bench path if present); skipped, with a "skip" line, when absent;
  (c) the first N documents of runs/explore/arch044-yn.txt (the Boolean read's yes/no corpus);
  (d) held-out TinyStories dev stories (as test_compose.py).
First, the FROZEN manifests of nr7-em and ov-st-mix4em are verified by sha256 (frozen_refs.py; allowlisted
drift only). Checks: at every position the full distribution (identical support, max |diff|); the native slot
memory equals the research state (_StS.state) at every position, and at every position where the
Boolean read's gate opens the comparison status over the native memory equals boolread.status
over the research state; bits (word mode exact to 1e-9; inside spelled words the
engine's f32 spelling copy key, as test_spell.py and test_compose.py, < 1e-4); greedy answers (identical ids).

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_compose_nr7.py [--num 50 --arith 100 --yn 30 --stories 40]
"""
import argparse, json, math, os, statistics, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(HERE, "..", "..", "..", "esoteric", "q-lm-arch"))
B = os.path.abspath(os.environ.get("QLM_BENCH") or os.path.join(HERE, "..", "..", "..", "qlm-bench"))
sys.path.insert(0, os.path.join(A, "v6"))
sys.path.insert(0, os.path.join(HERE, "..", "research"))
sys.path.insert(0, HERE)
import frozen_refs  # noqa: E402

problems, drift, n_files = frozen_refs.verify(A)
for p, why in drift:
    print(f"  allowlisted drift: {p}: {why}", flush=True)
if problems:
    print("FAILED: frozen reference drift: " + "; ".join(problems))
    sys.exit(1)
print(f"  ok   frozen reference: {n_files} files at their recorded sha256 ({len(drift)} allowlisted drifts)", flush=True)
os.chdir(A)
import arch_candidate as AC  # noqa: E402
import arch_gates as G  # noqa: E402
import boolread as BR  # noqa: E402
import lamdev as LD  # noqa: E402
import numread as NR  # noqa: E402
import qlm  # noqa: E402

SPEC = "docs/tables/explore/candidates/nr7-em.json"
ap = argparse.ArgumentParser()
ap.add_argument("--num", type=int, default=50)
ap.add_argument("--arith", type=int, default=100)
ap.add_argument("--yn", type=int, default=30)
ap.add_argument("--stories", type=int, default=40)
ap.add_argument("--greedy", type=int, default=12)
ap.add_argument("--out", default=None)
args = ap.parse_args()
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


t0 = time.time(); ref = LD.load(SPEC); t_ref = time.time() - t0
t0 = time.time(); cand = AC.load(A, SPEC); t_nat = time.time() - t0
print(f"loaded: research {t_ref:.1f}s, native {t_nat:.1f}s", flush=True)
ov = ref.inner
words = [w for w, _ in sorted(ov.base_index.items(), key=lambda x: x[1])]
check(words == [w for w, _ in sorted(((w, i) for w, i in cand.model.index.items() if i < cand.model.END), key=lambda x: x[1])]
      and cand.composition.n_vocab == ref.n_vocab,
      f"data: the base words ({len(words):,}) and the extended vocabulary ({ref.n_vocab:,}) equal the research backend's")
if not os.environ.get("QLM_NR7_NATIVE"):
    raise ValueError("set QLM_NR7_NATIVE to the template-bearing nr7-em parity fixture")
native = qlm.load(os.environ["QLM_NR7_NATIVE"])
if native.id != "d6a69d3d9467c992fb83962a77631a0d11ec16382ee350483e1370964455cd47":
    raise ValueError("expected the Rust nr7 native parity fixture")
print(f"native template checkpoint {native.id}", flush=True)
comp = native.composition
check(native.sections.read_templates() is not None, "native scorer templates present")
check(comp.config == cand.composition.config and comp.n_vocab == ref.n_vocab, "matching composition and vocabulary")


check(native.sections._same_stages(cand.composition),
      "independent stage sections including tables, masks and order match")

def native_session(limit):
    return comp.session(native.engine, limit)


print("    stages:", native_session(4).stages, flush=True)
cmp = cand.comparison
bgate = G.load_gate(ref.bool, G.bool_key, 3, words, ref.lam_a, ref.lam_b, ref.min_lam)


def lines_ids(lines):
    out = []
    for line in lines:
        out += ref.encode(line) + [ref.END]
    return out


def held_out(n):
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, line) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, line))
    pool = [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000][:3000]
    return [t for t in pool if ref.SPELL in ref.encode(t)][:n]


num = [json.loads(x) for x in open("runs/explore/arch045-numC-dev.jsonl")][: args.num]
num = [[f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"] for d in num]
arith_path, arith_absent = frozen_refs.fresh_arithmetic(B)
if arith_absent:
    print(f"  skip arithmetic: {arith_absent}", flush=True)
arith = [json.loads(x) for x in open(arith_path)][: args.arith] if arith_path else []
yn = [json.loads(x) for x in open("runs/explore/arch044-yn.txt")][: args.yn]
sets = {
    # (documents as ids, the prompt of each greedy answer)
    "numC-dev": [(lines_ids(d), lines_ids(d[:-1]) + ref.encode(d[-1].split(":", 1)[0].strip() + " :")) for d in num],
    **({"arithmetic": [(ref.encode(d["context"]), ref.encode(d["context"])) for d in arith]} if arith else {}),
    "yes-no": [(lines_ids(d), lines_ids(d[:-1]) + ref.encode(d[-1].split(":", 1)[0].strip() + " :")) for d in yn],
    "ts-dev": [(ref.encode(t), None) for t in held_out(args.stories)],
}
S = {"state_pos": 0, "state_diff": 0, "status": 0, "status_diff": 0, "status_kinds": {}}


def compare_state(r, n):
    """Native slot memory against the research state; the status where the Boolean gate opens."""
    rs = r.inner.inner.state  # _NS -> _OS -> _StS
    ns = n.slot_state()
    S["state_pos"] += 1
    same = {int(k): {int(c): tuple(map(int, f)) for c, f in v.items()} for k, v in rs.items()} == \
        {k: {c: tuple(f) for c, f in v.items()} for k, v in ns.items()}
    S["state_diff"] += not same
    if n.spelling:
        return
    w = n.words
    k = (w[-2] if len(w) > 1 else None, w[-1] if w else None, NR.qtype(w))
    if bgate.lam(G.bool_key(k)) < ref.min_lam:
        return
    q = BR.question_ids(w, ov.base_index)
    a, b = BR.status(r.inner.inner, q), cmp.status(q, ns)
    S["status"] += 1
    S["status_diff"] += a != b
    S["status_kinds"][str(a)] = S["status_kinds"].get(str(a), 0) + 1


def run(name, docs):
    worst, worst_spell, nspell, support_diff, pos, words_diff = 0.0, 0.0, 0, 0, 0, 0
    nat_lp, ref_lp, t_r, t_n = 0.0, 0.0, [], []
    for x, _ in docs:
        r, n = ref.session(len(x) + 4), native_session(len(x) + 4)
        for t in x:
            compare_state(r, n)
            t0 = time.perf_counter(); a = np.asarray(r.next_log_probs()); t_r.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); b = np.asarray(n.next_log_probs()); t_n.append(time.perf_counter() - t0)
            fa, fb = np.isfinite(a), np.isfinite(b)
            if not np.array_equal(fa, fb):
                support_diff += 1
            elif n.spelling:
                worst_spell = max(worst_spell, float(np.abs(a[fa] - b[fb]).max())); nspell += 1
            else:
                worst = max(worst, float(np.abs(a[fa] - b[fb]).max()))
            ref_lp += a[t]; nat_lp += b[t]
            r.push_unscored(t); n.push_unscored(t)
            pos += 1
        words_diff += n.words != r.words
    agree, sample = 0, []
    prompts = [(x, p) for x, p in docs if p is not None]
    prompt_worst = 0.0
    for x, p in prompts:
        outs, first = [], []
        for s in (ref.session(len(p) + args.greedy + 4), native_session(len(p) + args.greedy + 4)):
            for t in p:  # the prompt unscored, as the harness pushes a context
                s.push_unscored(t)
            first.append(np.asarray(s.next_log_probs()))
            g = []
            for _ in range(args.greedy):
                t = int(np.argmax(s.next_log_probs()))
                g.append(t)
                if t == ref.END:
                    break
                s.push_unscored(t)
            outs.append(g)
        agree += outs[0] == outs[1]
        f = np.isfinite(first[0])
        prompt_worst = max(prompt_worst, float(np.abs(first[0][f] - first[1][f]).max()))
        if len(sample) < 3:
            sample.append(ov.decode([t for t in outs[1] if t != ref.END]))
    nb = sum(sum(1 for t in x if t < ov.V) for x, _ in docs)
    bits = (-ref_lp / math.log(2) / max(nb, 1), -nat_lp / math.log(2) / max(nb, 1))
    check(support_diff == 0 and worst < 1e-9 and worst_spell < 1e-4 and words_diff == 0,
          f"{name}: {len(docs)} documents, {pos:,} positions: full distributions max |diff| word mode {worst:.2e}, inside "
          f"spelled words {worst_spell:.2e} ({nspell} positions; the spelling copy key is f32 in the engine), support "
          f"differences {support_diff}, word streams differing {words_diff}")
    check(abs(bits[0] - bits[1]) < 1e-6, f"{name}: bits per base token research {bits[0]:.9f}, native {bits[1]:.9f}")
    if prompts:
        check(agree == len(prompts) and prompt_worst < 1e-4,
              f"{name}: prompts pushed unscored: next distribution max |diff| {prompt_worst:.2e}; greedy answers "
              f"identical {agree}/{len(prompts)} (native e.g. {sample})")
    print(f"    {name}: next_log_probs median ms research {1e3 * statistics.median(t_r):.2f}, native "
          f"{1e3 * statistics.median(t_n):.2f} (shared machine)", flush=True)
    report[name] = {"docs": len(docs), "positions": pos, "max_abs_diff": worst, "max_abs_diff_spelling": worst_spell,
                    "spelling_positions": nspell, "support_diff": support_diff,
                    "bits_per_base_token": bits, "greedy_identical": [agree, len(prompts)],
                    "next_ms_median": [1e3 * statistics.median(t_r), 1e3 * statistics.median(t_n)]}


for name, docs in sets.items():
    run(name, docs)
check(S["state_diff"] == 0, f"slot memory: native equals the research state at all {S['state_pos']:,} positions")
check(S["status_diff"] == 0 and S["status"] > 0,
      f"Boolean read: comparison status over the native slot memory equals boolread.status over the research state at "
      f"all {S['status']:,} gated positions ({S['status_kinds']})")
report["state"] = S
if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAILED: " + "; ".join(fails) if fails else "all checks passed")
sys.exit(1 if fails else 0)
