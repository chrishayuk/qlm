"""Check the frozen nr7-em dependency manifest, reject a legacy policy-only
session, and compare a native template checkpoint with a separately loaded
research base. Use the three outputs of the Rust nr7_fixture example.
The full research implementation comparison runs in test_compose_nr7.py.

1. the checkpoint: composition section (stage order, exact prefix, slot rules), numeric_read and read_policy sections,
   the dependency manifest with nr7-em's FROZEN.sha256 (and ov-st-mix4em's within it) and every file they list;
   the composition's configuration equals the research-built native composition's (python/research/arch_candidate.py,
   itself parity-tested against the research stack by test_compose_nr7.py);
2. distributions: ``qlm.load(CKPT).session()`` against the independently loaded base with the same verified stage data on test_compose_nr7.py's independent sets
   (numC-dev, the fresh arithmetic set, yes-no, held-out TinyStories): the full distribution at every position
   bit-identical (sha256 of the float64 distributions), total log-probabilities, greedy answers and value traces equal;
3. self-contained: the same run in a subprocess, ``python -I`` under sandbox-exec with the research layer unreadable
   (q-lm-arch and python/research). An audit hook must see zero research reads.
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
import lamdev as LD  # noqa: E402
from qlm.block import MissingDerivationPolicy, UnsupportedCharacter  # noqa: E402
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
if model.id != "ab75cba859705b104f7ca68f6e27cd4a37e3adb233bc580b5439e669bba47f90":
    raise ValueError("expected the Rust policy-only fixture")
if sec.read_templates() is None:
    for start in (lambda: model.session(8), lambda: model.composition.session(model.engine, 8)):
        try:
            start()
        except MissingDerivationPolicy as exc:
            check("derivation policy" in str(exc), f"legacy session refused: {exc}")
        else:
            raise AssertionError("a legacy scorer without templates was accepted")
    report["legacy_refusal"] = model.id
    if not os.environ.get("QLM_NR7_NATIVE"):
        raise ValueError("legacy input verified, set QLM_NR7_NATIVE to run native parity")
    CK = os.path.abspath(os.environ["QLM_NR7_NATIVE"])
    problems, _, _ = frozen_refs.verify(A, CK)
    if problems:
        raise ValueError(f"native dependency mismatch: {problems}")
    model = qlm.load(CK)
    if model.id != "d6a69d3d9467c992fb83962a77631a0d11ec16382ee350483e1370964455cd47":
        raise ValueError("expected the Rust template fixture over the original nr7-em arrays")
    print(f"native template checkpoint {model.id}", flush=True)
    check(model.sections.read_templates() is not None, "native scorer templates present")
    check(model.sections.read_policy()["name"] == NP.NAME, "same selector family")
    check(model.sections.composition == sec.composition, "same ordered composition")
    check(sec.read_policy()["params"].keys() == model.sections.read_policy()["params"].keys(),
          "same set of scorer arrays")
    for name, array in sec.read_policy()["params"].items():
        other = model.sections.read_policy()["params"][name]
        check(array.shape == other.shape and array.dtype == other.dtype
              and array.tobytes() == other.tobytes(), f"exact scorer array {name}")
t0 = time.time(); comp = model.composition; t_comp = time.time() - t0
t0 = time.time(); cand = AC.load(A, SPEC); t_cand = time.time() - t0
print(f"loaded: checkpoint {t_load:.1f}s + composition {t_comp:.1f}s; research-built native {t_cand:.1f}s", flush=True)
check(comp.config == cand.composition.config and comp.n_vocab == cand.composition.n_vocab,
      "the checkpoint's composition configuration equals the research-built composition's")
check(model.sections._same_stages(cand.composition),
      "independent stage sections including tables, masks and order match")

report["checkpoint"] = {"id": model.id, "dependencies": len(deps), "load_seconds": t_load, "composition_seconds": t_comp}


# 2. distributions: the same documents as test_compose_nr7.py (ids from the checkpoint's text layer)
original = LD.load(SPEC)
raw_refusals = 0


def historical_ids(text):
    global raw_refusals
    ids = list(map(int, original.encode(text)))
    try:
        encoded = model.encode(text)
    except UnsupportedCharacter:
        raw_refusals += 1
    else:
        if list(encoded) != ids:
            raise ValueError("representable reference and engine IDs differ")
    return ids


def lines_ids(lines):
    out = []
    for line in lines:
        out += historical_ids(line) + [model.END]
    return out


def held_out(n):
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, line) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, line))
    pool = [" ".join(line for _, line in v) + " ." for v in st.values() if v[0][0] >= 3000][:3000]
    sp = model.sections.spell_vocab().spell_id
    # Freeze exactly the research IDs used by test_compose_nr7. The
    # historical corpus includes literal <unk> and other unsupported text.
    # Compare the encoder on representable documents and record explicit
    # text refusals separately. Never drop a document or change its IDs.
    docs = []
    for text in pool:
        if len(docs) == n:
            break
        if sp in original.encode(text):
            docs.append((historical_ids(text), None))
    if len(docs) != n:
        raise ValueError("incomplete historical ts-dev panel")
    return docs


num = [json.loads(x) for x in open("runs/explore/arch045-numC-dev.jsonl")][: args.num]
num = [[f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"] for d in num]
arith_path, arith_absent = frozen_refs.fresh_arithmetic(B)
if arith_absent:
    print(f"  skip arithmetic: {arith_absent}", flush=True)
arith = [json.loads(x) for x in open(arith_path)][: args.arith] if arith_path else []
yn = [json.loads(x) for x in open("runs/explore/arch044-yn.txt")][: args.yn]
qa = lambda d: (lines_ids(d), lines_ids(d[:-1]) + historical_ids(d[-1].split(":", 1)[0].strip() + " :"))  # noqa: E731
sets = {
    "numC-dev": [qa(d) for d in num],
    **({"arithmetic": [(historical_ids(d["context"]), historical_ids(d["context"])) for d in arith]} if arith else {}),
    "yes-no": [qa(d) for d in yn],
    "ts-dev": held_out(args.stories),
}
t0 = time.time()
report["raw_text_refusals"] = raw_refusals
print(f"historical ID inputs, unsupported raw strings on {raw_refusals} encoding calls", flush=True)
# Only the stages come from this independent archive. Its story arrays
# differ, so use the original research-built base for every reference row.
reference = qlm.load(os.environ["QLM_NR7_REFERENCE"])
if reference.id != "97cd2d6fe5d2875a3fea694fba893750c955faa432d49b9270dc5aabb9bec2c3":
    raise ValueError("expected the independently archived nr7 stage reference")
if not reference.sections._same_stages(cand.composition):
    raise ValueError("the reference stages differ from the research-built composition")
want = R.run_docs(lambda n: reference.composition.session(cand.engine, n), sets, args.greedy)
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

# 3. self-contained: python -I, the research layer unreadable and an audit hook
prompts = ["Question: What is 23 minus 45?\nAnswer:", "Question: Tom had 12 apples and ate 5. How many are left?\nAnswer:",
           "Question: Lily has 3 bags with 4 marbles each. How many marbles does she have?\nAnswer:"]
with tempfile.TemporaryDirectory() as tmp:
    docs = os.path.join(tmp, "docs.json"); out = os.path.join(tmp, "out.json"); prof = os.path.join(tmp, "isolate.sb")
    json.dump({"sets": sets, "greedy": args.greedy, "prompts": prompts}, open(docs, "w"))
    open(prof, "w").write(f"""(version 1)
(allow default)
(deny file-read* (subpath "{os.path.dirname(A)}"))
(deny file-read* (subpath "{RESEARCH}"))
""")
    denied = subprocess.run(["sandbox-exec", "-f", prof, "cat", os.path.join(A, SPEC)], capture_output=True, text=True)
    check(denied.returncode != 0 and "not permitted" in denied.stderr and SPEC in denied.stderr, f"isolation: reading {SPEC} is denied ({denied.stderr.strip()[-40:]})")
    env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "TMPDIR", "QLM_ARCH")}
    t0 = time.time()
    p = subprocess.run(["sandbox-exec", "-f", prof, sys.executable, "-I", RUNNER, CK, docs, out], cwd=tmp, env=env,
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
check(p.returncode == 0 and not research_opened,
      f"isolated native checkpoint (python -I, sandbox-exec): research reads {research_opened}")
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
