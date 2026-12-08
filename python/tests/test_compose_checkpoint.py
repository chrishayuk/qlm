"""The complete nr7-em checkpoint (python/bin/qlm_write_sections.py --spec .../nr7-em.json): the model, its whole
composition and its computation reads from the checkpoint alone, the derivation policy registered by name.

1. the checkpoint: composition section (stage order, exact prefix, slot rules), numeric_read and read_policy sections,
   the dependency manifest with nr7-em's FROZEN.sha256 (and ov-st-mix4em's within it) and every file they list;
   the composition's configuration equals the research-built native composition's (python/research/arch_candidate.py,
   itself parity-tested against the research stack by test_compose_nr7.py);
2. distributions: ``qlm.load(CKPT).session()`` against that composition on test_compose_nr7.py's independent sets
   (numC-dev, the fresh arithmetic set, yes-no, held-out TinyStories): the full distribution at every position
   bit-identical (sha256 of the float64 distributions), total log-probabilities, greedy answers and value traces equal;
3. self-contained: the same run in a subprocess, ``python -I`` under sandbox-exec with the research layer unreadable
   (q-lm-arch and python/research) but for the registered policy module (python/research/numop_policy.py) and the
   code it runs (v6/numop.py); an audit hook lists every file Python opened: no other research file; results equal;
4. the model-level API (``push_text``, ``generate``, ``trace``) on a few prompts, in that isolated run.

First, the frozen reference is pinned by sha256 (frozen_refs.py): every file the FROZEN manifests and the checkpoint's
dependency manifest list must have its recorded hash now, unless its drift is allowlisted with a reason
(frozen-drift-allowlist.json); otherwise the suite fails before comparing anything. The fresh arithmetic set is a
parity input (pinned by sha256; skipped, and said so, when absent): see frozen_refs.fresh_arithmetic.

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_compose_checkpoint.py CKPT [--num 50 ...]
"""
import argparse, importlib.util, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(HERE, "..", "..", "..", "esoteric", "q-lm-arch"))
B = os.path.abspath(os.environ.get("QLM_BENCH") or os.path.join(HERE, "..", "..", "..", "qlm-bench"))
RESEARCH = os.path.abspath(os.path.join(HERE, "..", "research"))
RUNNER = os.path.abspath(os.path.join(HERE, "..", "bin", "qlm_run_checkpoint.py"))
POLICY = os.path.join(RESEARCH, "numop_policy.py")
sys.path.insert(0, os.path.join(A, "v6"))
sys.path.insert(0, RESEARCH)
sys.path.insert(0, HERE)
import frozen_refs  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--num", type=int, default=50)
ap.add_argument("--arith", type=int, default=100)
ap.add_argument("--yn", type=int, default=30)
ap.add_argument("--stories", type=int, default=40)
ap.add_argument("--greedy", type=int, default=12)
ap.add_argument("--out", default=None)
args = ap.parse_args()
CK = os.path.abspath(args.ckpt)
# 0. the frozen reference, pinned by sha256 (before anything is imported from it)
problems, drift, n_files = frozen_refs.verify(A, CK)
for p, why in drift:
    print(f"  allowlisted drift: {p}: {why}", flush=True)
if problems:
    for p in problems:
        print(f"  FAIL frozen reference: {p}", flush=True)
    print("FAIL", len(problems), "failures")
    sys.exit(1)
print(f"  ok   frozen reference: {n_files} files at their recorded sha256 ({len(drift)} allowlisted drifts)", flush=True)
os.chdir(A)
import arch_candidate as AC  # noqa: E402
import numop_policy as NP  # noqa: E402
import qlm  # noqa: E402

spec = importlib.util.spec_from_file_location("qlm_run_checkpoint", RUNNER)
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
SPEC = "docs/tables/explore/candidates/nr7-em.json"
fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


# 1. the checkpoint
t0 = time.time(); model = qlm.load(CK); t_load = time.time() - t0
sec = model.sections
deps = {d["path"] for d in sec.dependencies}
frozen = [f"docs/tables/explore/candidates/{c}.FROZEN.sha256" for c in ("nr7-em", "ov-st-mix4em")]
listed = {line.split(None, 1)[1].strip() for f in frozen for line in open(f) if line.strip()}
check(sec.composition == ["exact_memory", "mask_terms", "slots", "spell", "numeric_read"]
      and set(frozen) <= deps and listed <= deps and sec.read_policy()["name"] == NP.NAME,
      f"checkpoint {model.id[:12]}…: composition {sec.composition}; dependencies {len(deps)} files, with "
      f"{len(frozen)} FROZEN manifests and their {len(listed)} files; read policy {NP.NAME}")
try:
    model.session(8)
    unregistered = None
except LookupError as e:
    unregistered = str(e)
check(unregistered is not None and NP.NAME in unregistered, f"without the policy registered, session() is refused: {unregistered}")
NP.register()
check(NP.NAME in qlm.read_policies(), f"registered: {qlm.read_policies()}")
t0 = time.time(); comp = model.composition; t_comp = time.time() - t0
t0 = time.time(); cand = AC.load(A, SPEC); t_cand = time.time() - t0
print(f"loaded: checkpoint {t_load:.1f}s + composition {t_comp:.1f}s; research-built native {t_cand:.1f}s", flush=True)
check(comp.config == cand.composition.config and comp.n_vocab == cand.composition.n_vocab,
      "the checkpoint's composition configuration equals the research-built composition's")
report["checkpoint"] = {"id": model.id, "dependencies": len(deps), "load_seconds": t_load, "composition_seconds": t_comp}


# 2. distributions: the same documents as test_compose_nr7.py (ids from the checkpoint's text layer)
def lines_ids(lines):
    out = []
    for line in lines:
        out += model.encode(line) + [model.END]
    return out


def held_out(n):
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, line) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, line))
    pool = [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000][:3000]
    sp = model.sections.spell_vocab().spell_id
    return [t for t in pool if sp in model.encode(t)][:n]


num = [json.loads(x) for x in open("runs/explore/arch045-numC-dev.jsonl")][: args.num]
num = [[f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"] for d in num]
arith_path, arith_absent = frozen_refs.fresh_arithmetic(B)
if arith_absent:
    print(f"  skip arithmetic: {arith_absent}", flush=True)
arith = [json.loads(x) for x in open(arith_path)][: args.arith] if arith_path else []
yn = [json.loads(x) for x in open("runs/explore/arch044-yn.txt")][: args.yn]
qa = lambda d: (lines_ids(d), lines_ids(d[:-1]) + model.encode(d[-1].split(":", 1)[0].strip() + " :"))  # noqa: E731
sets = {
    "numC-dev": [qa(d) for d in num],
    **({"arithmetic": [(model.encode(d["context"]), model.encode(d["context"])) for d in arith]} if arith else {}),
    "yes-no": [qa(d) for d in yn],
    "ts-dev": [(model.encode(t), None) for t in held_out(args.stories)],
}
t0 = time.time()
want = R.run_docs(lambda n: cand.session(n), sets, args.greedy)
t_ref = time.time() - t0
t0 = time.time()
got = R.run_docs(lambda n: model.session(n)._s, sets, args.greedy)
t_ck = time.time() - t0
for name in sets:
    a, b = want[name], got[name]
    nt = sum(len(t) for t in a["traces"])
    check(a == b, f"{name}: {len(sets[name])} documents, {a['positions']} positions: distributions bit-identical "
          f"(sha256 {b['sha256'][:12]}… both), log-prob {b['logprob']:.6f} both, greedy {len(b['greedy'])} equal, "
          f"{nt} value traces equal")
report["in_process"] = {k: {x: v[x] for x in ("sha256", "logprob", "positions")} for k, v in got.items()}
report["seconds"] = {"research_built": t_ref, "checkpoint": t_ck}

# 3. self-contained: python -I, the research layer unreadable but for the policy module, an audit hook
prompts = ["Question: What is 23 minus 45?\nAnswer:", "Question: Tom had 12 apples and ate 5. How many are left?\nAnswer:",
           "Question: Lily has 3 bags with 4 marbles each. How many marbles does she have?\nAnswer:"]
numop_py = os.path.join(A, "v6", "numop.py")
with tempfile.TemporaryDirectory() as tmp:
    docs = os.path.join(tmp, "docs.json"); out = os.path.join(tmp, "out.json"); prof = os.path.join(tmp, "isolate.sb")
    json.dump({"sets": sets, "greedy": args.greedy, "prompts": prompts}, open(docs, "w"))
    open(prof, "w").write(f"""(version 1)
(allow default)
(deny file-read* (subpath "{os.path.dirname(A)}"))
(allow file-read* (literal "{numop_py}"))
(deny file-read* (subpath "{RESEARCH}"))
(allow file-read* (literal "{POLICY}"))
""")
    denied = subprocess.run(["sandbox-exec", "-f", prof, "cat", os.path.join(A, SPEC)], capture_output=True, text=True)
    check(denied.returncode != 0 and "not permitted" in denied.stderr, f"isolation: reading {SPEC} is denied ({denied.stderr.strip()[-40:]})")
    env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "TMPDIR", "QLM_ARCH")}
    t0 = time.time()
    p = subprocess.run(["sandbox-exec", "-f", prof, sys.executable, "-I", RUNNER, CK, POLICY, docs, out], cwd=tmp, env=env,
                       capture_output=True, text=True)
    t_iso = time.time() - t0
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-4000:])
    iso = json.load(open(out)) if p.returncode == 0 else {"results": {}, "opened": [], "api": []}


def source(f):
    """A bytecode cache (__pycache__/m.cpython-NN.pyc, an attempt the sandbox denies) counts as its source m.py."""
    d, b = os.path.split(os.path.abspath(f))
    if os.path.basename(d) == "__pycache__" and b.endswith(".pyc"):
        return os.path.join(os.path.dirname(d), b.split(".")[0] + ".py")
    return os.path.abspath(f)


research_opened = sorted({source(f) for f in iso["opened"]
                          if source(f).startswith(os.path.dirname(A) + os.sep) or source(f).startswith(RESEARCH + os.sep)})
check(p.returncode == 0 and research_opened == sorted([numop_py, POLICY]),
      f"isolated run (python -I, sandbox-exec, {t_iso:.0f}s): {len(iso['opened'])} files opened, research files "
      f"{[os.path.relpath(f, os.path.dirname(os.path.dirname(A))) for f in research_opened]} (the policy module and the code "
      f"it runs; their bytecode caches counted as them)")
for name in sets:
    check(iso["results"].get(name) == want[name], f"isolated {name}: distributions, log-prob, greedy and traces equal")
report["isolated"] = {"opened": len(iso["opened"]), "research_opened": research_opened,
                      "non_research_opened": [f for f in iso["opened"] if source(f) not in research_opened and CK not in f][:40]}

# 4. the model-level API in the isolated run
for a in iso["api"]:
    top = [(t["value"], t["top"], round(t["p_value"], 4)) for t in a["trace"]]
    print(f"    {a['prompt']!r} -> {a['generated']!r}; trace {top}")
check(len(iso["api"]) == len(prompts) and all(a["generated"] for a in iso["api"]),
      "model.session(): push_text, generate(max_tokens=20) and trace() run from the checkpoint alone")
report["api"] = iso["api"]

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
