"""The native composition (qlm.transitional.Composition, qlm.transitional.ComposedSession) of the frozen candidate
ov-st-mix4em, against the research stack q-lm-arch v6/openvocab.py over v6/state.py over
v6/entcons.py over v6/ngram.py over v6/engine_candidate.py (loaded by lamdev.load, unchanged).

The native composition is built by python/research/arch_candidate.py, which reads the
candidate's artifacts and hands data to the engine; every prediction is the engine's. Checks:

1. data: the reader's masks and token ids equal the research backends' own;
2. every position of held-out TinyStories dev stories (line >= 3000 of data/ts/dev.txt; the
   stories with out-of-vocabulary words first), QA documents (runs/explore/arch033-qa-full.txt,
   the QA component of the pre-training text, as test_slot_state.py) and two texts with repeated
   invented names (as test_spell.py; they exercise the spelling copy memory): full distributions
   over the extended vocabulary (identical support, max abs diff);
3. held-out bits per base token and per id, research stack against native (TinyStories only);
4. greedy continuations of prompts (story openings and QA questions): identical ids;
5. throughput (scoring, ids/s and base tokens/s; median of repeats on a shared machine) and
   resident memory (separate processes).

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_compose.py [--stories 40 --qa 20]
"""
import argparse, json, os, resource, statistics, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(HERE, "..", "..", "..", "esoteric", "q-lm-arch"))
sys.path.insert(0, os.path.join(A, "v6"))
sys.path.insert(0, os.path.join(HERE, "..", "research"))
os.chdir(A)
import arch_candidate as AC  # noqa: E402
import lamdev as LD  # noqa: E402

SPEC = "docs/tables/explore/candidates/ov-st-mix4em.json"
ap = argparse.ArgumentParser()
ap.add_argument("--stories", type=int, default=40)
ap.add_argument("--qa", type=int, default=20)
ap.add_argument("--prompts", type=int, default=12)
ap.add_argument("--greedy", type=int, default=40, help="ids per greedy continuation")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--rss", choices=("python", "native"), help="(internal) report resident memory of one stack")
ap.add_argument("--ids", help="(internal, with --rss) JSON file of the documents' ids")
ap.add_argument("--out", default=None)
args = ap.parse_args()


def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip()) / 1024


def held_out(n):
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, line) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, line))
    return [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000][:n]


def qa_docs(n):
    docs, cur = [], []
    for line in open("runs/explore/arch033-qa-full.txt"):
        cur.append(line.strip())
        if line.startswith(("answer :", "a :")) or (len(cur) > 1 and cur[-2].endswith("?") and not line.startswith(("answer", "a :"))):
            docs.append(cur); cur = []
        if len(docs) == n:
            break
    return [" ".join(d) for d in docs]


if args.rss:  # one stack in this process: memory after load and after scoring 20 stories
    base_mb = rss_mb()
    t0 = time.time()
    be = LD.load(SPEC) if args.rss == "python" else AC.load(A, SPEC)
    load_s = time.time() - t0
    ids = json.load(open(args.ids))  # encoded by the parent (text encoding is the research layer's)
    loaded = rss_mb()
    for x in ids:
        s = be.session(len(x) + 2)
        for t in x:
            s.push(t)
    print(json.dumps({"start_mb": base_mb, "loaded_mb": loaded, "after_run_mb": rss_mb(), "load_s": load_s,
                      "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}))
    sys.exit(0)

fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


ref = LD.load(SPEC)
t0 = time.time(); cand = AC.load(A, SPEC); report["native_load_s"] = time.time() - t0
st = ref.inner; ent = st.inner
mk = cand.masks

# 1. data
same = {"names": np.array_equal(mk["names"], ent.names), "entity": np.array_equal(mk["entity"], st.ent[:len(mk["entity"])]),
        "content": np.array_equal(mk["content"], st.content),
        "slot_of": np.array_equal(mk["slot_of"][: len(st.cls)], st.cls[: len(mk["slot_of"])]),
        "pronouns": sorted(mk["pronouns"]) == sorted(st.pron), "label": mk["label"] == st.colon,
        "question": mk["question"] == st.qmark, "n_vocab": cand.composition.n_vocab == ref.n_vocab}
check(all(same.values()), f"the reader's data equal the research backends' ({', '.join(k for k, v in same.items() if v)})")
print("    config:", json.dumps(cand.composition.config)[:400], "...")
report["data_equal"] = same
report["config"] = cand.composition.config

# 2. full distributions
pool = held_out(3000)
with_oov = [t for t in pool if ref.SPELL in ref.encode(t)]
stories = with_oov[: args.stories]
qa = qa_docs(args.qa)
invented = ["Zorblat met Ezra at 7. Zorblat smiled at Ezra. Then Zorblat and Ezra ate 12 plums with Quillon.",
            "In 1999, Ezra paid 3 dollars for 12 eggs. Ezra gave the eggs to Mirabel. Mirabel thanked Ezra."]
texts = [("ts", t) for t in stories] + [("qa", t) for t in qa] + [("invented", t) for t in invented]
worst = {"ts": 0.0, "qa": 0.0, "invented": 0.0}; worst_spell = 0.0; npos = nspell = 0; support_ok = True; argmax_same = 0
diffs = []
for kind, t in texts:
    ids = ref.encode(t)
    a, b = ref.session(len(ids) + 2), cand.session(len(ids) + 2)
    for x in ids:
        pa, pb = np.asarray(a.next_log_probs()), b.next_log_probs()
        fa, fb = np.isfinite(pa), np.isfinite(pb)
        if not np.array_equal(fa, fb):
            support_ok = False
            continue
        d = float(np.abs(pa[fa] - pb[fb]).max())
        diffs.append(d)
        if b.spelling:
            worst_spell = max(worst_spell, d); nspell += 1
        else:
            worst[kind] = max(worst[kind], d)
        argmax_same += int(np.argmax(pa)) == int(np.argmax(pb))
        npos += 1
        a.push_unscored(x); b.push_unscored(x)
check(support_ok and max(worst.values()) < 1e-9 and worst_spell < 1e-4,
      f"full distributions at {npos} positions of {len(texts)} documents ({len(stories)} held-out stories, {len(qa)} QA, {len(invented)} with invented names): "
      f"identical support {support_ok}; max |diff| word mode {max(worst.values()):.2e} (stories {worst['ts']:.2e}, QA {worst['qa']:.2e}, invented {worst['invented']:.2e}), "
      f"spelling mode ({nspell} positions) {worst_spell:.2e}; argmax equal at {argmax_same}/{npos}")
report["full"] = {"documents": len(texts), "stories": len(stories), "qa": len(qa), "positions": npos, "spelling_positions": nspell,
                  "support_identical": support_ok, "max_abs_diff_word_mode": worst, "max_abs_diff_spelling_mode": worst_spell,
                  "median_abs_diff": float(np.median(diffs)), "argmax_equal": argmax_same,
                  "positions_over_1e-9": int(sum(d > 1e-9 for d in diffs))}


# 3. held-out bits
def score(mk_session, docs):
    tot = n_ids = n_base = 0
    for t in docs:
        ids = ref.encode(t); s = mk_session(len(ids) + 2)
        for x in ids:
            tot += s.push(x)
        n_ids += len(ids); n_base += len(ref.inner.encode(t))
    return tot, n_ids, n_base


bits = {}
for name, mks in (("python", ref.session), ("native", cand.session)):
    tot, n_ids, n_base = score(mks, stories)
    bits[name] = {"bits_per_base_token": -tot / n_base / np.log(2), "bits_per_id": -tot / n_ids / np.log(2), "ids": n_ids, "base_tokens": n_base}
check(abs(bits["python"]["bits_per_base_token"] - bits["native"]["bits_per_base_token"]) < 1e-6,
      f"held-out bits per base token ({len(stories)} stories, {bits['python']['base_tokens']} base tokens): "
      f"python {bits['python']['bits_per_base_token']:.6f}, native {bits['native']['bits_per_base_token']:.6f}")
report["bits"] = bits

# 4. greedy continuations
prompts = [t.split(" . ")[0] + " ." for t in held_out(args.prompts)]
prompts += [t[: t.rindex("?") + 1] for t in qa_docs(200)[-6:] if "?" in t]
agree = 0; examples = []
for p in prompts:
    ids = ref.encode(p)
    a, b = ref.session(len(ids) + args.greedy + 2), cand.session(len(ids) + args.greedy + 2)
    for x in ids:
        a.push_unscored(x); b.push_unscored(x)
    ga = []
    for _ in range(args.greedy):
        y = int(np.argmax(np.asarray(a.next_log_probs()))); ga.append(y); a.push_unscored(y)
    gb = b.greedy(args.greedy)
    agree += ga == gb
    if len(examples) < 4:
        examples.append({"prompt": p[-80:], "continuation": ref.decode(gb)})
check(agree == len(prompts), f"greedy continuations ({args.greedy} ids) identical on {agree}/{len(prompts)} prompts")
for e in examples:
    print(f"    ...{e['prompt']!r} -> {e['continuation']!r}")
report["greedy"] = {"identical": agree, "prompts": len(prompts), "ids_each": args.greedy, "examples": examples}

# 5. throughput (median of repeats) and memory
tp = {}
docs = stories
for name, mks in (("python", ref.session), ("native", cand.session), ("engine_only", None)):
    rates = []
    for _ in range(args.repeats):
        n_ids = n_base = 0; t0 = time.perf_counter()
        for t in docs:
            if mks is None:  # the base model alone (its story session), for scale
                ids = ref.inner.encode(t); s = cand.engine.story_session(len(ids) + 2, None)
            else:
                ids = ref.encode(t); s = mks(len(ids) + 2)
            for x in ids:
                s.push(x)
            n_ids += len(ids); n_base += len(ref.inner.encode(t))
        dt = time.perf_counter() - t0
        rates.append((n_ids / dt, n_base / dt))
    tp[name] = {"ids_s": statistics.median(r[0] for r in rates), "base_tokens_s": statistics.median(r[1] for r in rates),
                "all_ids_s": [round(r[0]) for r in rates]}
    print(f"    {name}: {tp[name]['ids_s']:.0f} ids/s, {tp[name]['base_tokens_s']:.0f} base tokens/s (median of {args.repeats}: {tp[name]['all_ids_s']})", flush=True)
tp["speedup"] = tp["native"]["ids_s"] / tp["python"]["ids_s"]
tp["loadavg"] = os.getloadavg()
report["throughput"] = tp
mem = {}
ids_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"test_compose_ids_{os.getpid()}.json")
json.dump([ref.encode(t) for t in held_out(20)], open(ids_path, "w"))
for which in ("python", "native"):
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--rss", which, "--ids", ids_path], capture_output=True, text=True,
                         env=dict(os.environ, QLM_ARCH=A))
    mem[which] = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else {"error": out.stderr[-500:]}
    print(f"    memory {which}: {mem[which]}", flush=True)
os.remove(ids_path)
report["memory"] = mem

if args.out:
    json.dump(report, open(args.out, "w"), indent=1, default=str)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
