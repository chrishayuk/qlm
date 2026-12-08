"""Run a suite (or some of its tasks) on one model and write a result record per task.

    .venv/bin/python -m qlm_bench.run --model qlm --checkpoint bc --key qlm-bc --split smoke
    .venv/bin/python -m qlm_bench.run --model hf --pretrained Qwen/Qwen3-0.6B-Base --revision <sha> --key qwen3-0.6b-base

Each task gives ``results/<split>/<key>/<task>.json`` (metrics, the manifest of how they were produced, throughput,
answer-format failures) and the item-level samples as JSONL in the artifacts directory, outside git
($QLM_BENCH_ARTIFACTS, default ~/chris-source/qlm-bench-artifacts), recorded by sha256. Evaluations that cannot
run are recorded too (status "unsupported" or "not-run"), never dropped.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = os.path.join(HERE, "tasks")
ARTIFACTS = os.environ.get("QLM_BENCH_ARTIFACTS") or os.path.expanduser("~/chris-source/qlm-bench-artifacts")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_bytes(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def git_head():
    try:
        rev = subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", HERE, "diff", "--quiet", "HEAD", "--", "."]) != 0
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def peak_rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if platform.system() == "Darwin" else r * 1024


def portable(text):
    """Committed records carry no home-directory paths: the home prefix becomes ~."""
    return text.replace(os.path.expanduser("~"), "~")


def engine_build(qlm):
    """The engine binary's sha256, and the build label from QLM_BENCH_ENGINE_BUILD ("unlabelled" when unset: the
    label is never inferred). A local build can carry the
    same version string (and an ENGINE_REVISION naming another commit) as the published wheel, so only the binary's
    hash says which engine ran."""
    import hashlib

    # qlm.ENGINE_BINARY is the public path (engine main after the 2026-12-08 review); the released 0.2.2 wheel
    # predates it, so fall back to the extension module's file until a release carries it.
    path = getattr(qlm, "ENGINE_BINARY", None) or qlm._engine.__file__
    return {"engine_binary": os.path.basename(path), "engine_binary_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "engine_build": os.environ.get("QLM_BENCH_ENGINE_BUILD", "unlabelled")}


def candidate_identity(checkpoint=None, backend=None, env=None):
    """The research code's identity, beside the checkpoint's. A research-code candidate is its spec file AND the code
    and artifacts its FROZEN.sha256 manifest lists (two candidates can share a byte-identical spec: nr6-em and
    nr7-em differ only in v6/numread.py), so the record carries the sha256 of that manifest and the research git
    revision. Sources, first found wins:
    - ``QLM_BENCH_CANDIDATE_MANIFEST`` (path to the FROZEN.sha256 file) and ``QLM_BENCH_CANDIDATE_GIT`` (commit or tag);
    - the backend's ``candidate_manifest`` / ``candidate_git`` attributes (supplied by the loader);
    - for a spec ``X.json``, a sibling ``X.FROZEN.sha256``.
    When the manifest is found, every file it lists is re-hashed relative to the repository root
    (``QLM_BENCH_CANDIDATE_ROOT``, else the manifest's git top level) and mismatches are recorded, never hidden.
    The git revision, when not supplied, is the manifest repository's HEAD (``-dirty`` if listed files differ from HEAD).
    All fields are None when no manifest exists (engine checkpoints, reference models)."""
    env = os.environ if env is None else env
    out = {"candidate_manifest": None, "candidate_manifest_sha256": None, "candidate_manifest_source": None,
           "candidate_manifest_verified": None, "candidate_manifest_mismatches": None, "candidate_git": None}
    path, src = env.get("QLM_BENCH_CANDIDATE_MANIFEST"), "env"
    if not path and backend is not None and getattr(backend, "candidate_manifest", None):
        path, src = backend.candidate_manifest, "loader"
    if not path and checkpoint and checkpoint.endswith(".json"):
        sib = checkpoint[:-len(".json")] + ".FROZEN.sha256"
        if os.path.isfile(sib):
            path, src = sib, "sibling"
    git = env.get("QLM_BENCH_CANDIDATE_GIT") or (getattr(backend, "candidate_git", None) if backend is not None else None)
    if not path:
        out["candidate_git"] = git
        return out
    if not os.path.isfile(path):
        raise FileNotFoundError(f"candidate manifest not found: {path}")
    path = os.path.abspath(path)
    out.update(candidate_manifest=path, candidate_manifest_sha256=sha256(path), candidate_manifest_source=src)
    root = env.get("QLM_BENCH_CANDIDATE_ROOT")
    if not root:
        try:
            root = subprocess.check_output(["git", "-C", os.path.dirname(path), "rev-parse", "--show-toplevel"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            root = None
    listed, bad = [], []
    for line in open(path):
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        want, rel = parts[0], parts[1].strip()
        listed.append(rel)
        f = os.path.join(root, rel) if root else None
        got = sha256(f) if f and os.path.isfile(f) else None
        if got != want:
            bad.append({"file": rel, "expected": want, "found": got})
    if root:
        out.update(candidate_manifest_verified=not bad, candidate_manifest_mismatches=bad)
    if not git and root:
        try:
            rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True,
                                          stderr=subprocess.DEVNULL).strip()
            dirty = subprocess.call(["git", "-C", root, "diff", "--quiet", "HEAD", "--", *listed],
                                    stderr=subprocess.DEVNULL) != 0
            git = rev + ("-dirty" if dirty else "")
        except Exception:
            git = None
    out["candidate_git"] = git
    return out


def make_model(a):
    if a.model == "qlm":
        from .lm import QLMEval

        from .registry import resolve

        lm = QLMEval(checkpoint=resolve(a.checkpoint), max_gen_toks=a.max_gen_toks,
                     boundaries=getattr(a, "boundaries", "sentences"))
        b = lm.backend
        prov = json.load(open(os.path.join(b.path, "manifest.json")))
        info = {"kind": "qlm", "checkpoint": a.checkpoint, "checkpoint_id": b.checkpoint_id,
                "footprint_bytes": dir_bytes(b.path), "arm": b.engine.arm, "story_memory": b.engine.story() is not None,
                "derived_from": prov.get("provenance", {}).get("derived_from"),
                "train_sentences": prov.get("data", {}).get("train_sentences"),
                "created": prov.get("created"), "vocabulary": b.n_vocab - 1, "boundaries": b.boundaries,
                "qlm_version": b.qlm.__version__, "engine_revision": getattr(b.qlm, "ENGINE_REVISION", None),
                **engine_build(b.qlm), **candidate_identity(None, None)}
        return lm, info
    if a.model == "backend":
        import importlib.util

        from .lm import BackendLM

        path, fn = a.loader.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("qlm_bench_research_loader", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        backend = getattr(mod, fn)(a.checkpoint)
        lm = BackendLM(backend, max_gen_toks=a.max_gen_toks)
        info = {"kind": "research-code backend (labelled: not an engine checkpoint)", "loader": a.loader,
                "loader_sha256": sha256(path), "checkpoint": a.checkpoint,
                "checkpoint_sha256": sha256(a.checkpoint) if a.checkpoint and os.path.isfile(a.checkpoint) else None,
                "describe": getattr(backend, "describe", None),
                **candidate_identity(a.checkpoint, backend)}
        return lm, info
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=a.pretrained, revision=a.revision or "main", device=a.device, batch_size=a.batch_size,
              dtype=a.dtype)  # HFLM's own default max_gen_toks (256), as for QLM
    assert lm.max_gen_toks == a.max_gen_toks, (lm.max_gen_toks, a.max_gen_toks)
    n_params = sum(p.numel() for p in lm.model.parameters())
    info = {"kind": "hf", "pretrained": a.pretrained, "revision": a.revision, "device": a.device, "dtype": a.dtype,
            "parameters": n_params, "footprint_bytes": n_params * lm.model.dtype.itemsize}
    return lm, info


def smoke_selection(spec, tm):
    if "smoke_stratify" in spec:
        st = spec["smoke_stratify"]
        task = tm.load([spec["task"]])["tasks"][spec["task"]]
        seen, idx = {}, []
        for i, d in enumerate(task.test_docs()):
            v = d[st["field"]]
            if seen.get(v, 0) < st["per_value"]:
                seen[v] = seen.get(v, 0) + 1
                idx.append(i)
        return {"samples": {spec["task"]: idx}}
    return {"limit": spec["smoke_limit"]}


def format_failures(samples):
    """Per filter, the fraction of generations from which no answer could be extracted."""
    out = {}
    for s in samples:
        if s.get("filter") is None:
            continue
        r = s.get("filtered_resps")
        r = r[0] if isinstance(r, list) and r else r
        if not isinstance(r, str):  # a log-likelihood task: nothing to extract
            continue
        bad = r.strip() in ("[invalid]", "")
        n, k = out.get(s["filter"], (0, 0))
        out[s["filter"]] = (n + 1, k + bad)
    return {f: k / n for f, (n, k) in out.items()}


def gold_answer(s):
    """The gold answer's text of one logged sample: the target choice, or the generation target (GSM8K: after ####)."""
    args, t = s.get("arguments"), s.get("target")
    if isinstance(t, int) and args and isinstance(args[0], (list, tuple)) and len(args[0]) == 2 and isinstance(args[0][1], str):
        return args[t][1] if t < len(args) else None
    if isinstance(t, str):
        return t.split("####")[-1].strip() if "####" in t else t
    return None


def expressible(lm, samples):
    """For a closed-vocabulary model, the fraction of gold answers it can write at all (an upper bound on its score)."""
    b = getattr(lm, "backend", None)
    if b is None or getattr(b, "unk", None) is None:
        return None
    golds = [gold_answer(s) for s in samples if s.get("filter") in (None, "none", "strict-match")]
    golds = [g for g in golds if g]
    if not golds:
        return None
    return sum(b.unk not in b.encode(g) for g in golds) / len(golds)


def dataset_revision(spec, tm):
    """The revisions the task's configuration passes to load_dataset (``dataset_kwargs.revision`` or ``@<commit>`` in
    hf:// data files), and the loaded splits' sizes and fingerprints. A hub dataset without a revision is reported
    as unpinned."""
    import re

    out = {}
    for name, t in tm.load([spec["task"]])["tasks"].items():
        kw = t.config.dataset_kwargs or {}
        urls = [u for v in (kw.get("data_files") or {}).values() for u in ([v] if isinstance(v, str) else v)]
        pins = sorted({m for u in urls for m in re.findall(r"hf://datasets/[^@/]+/[^@/]+@([0-9a-f]{40})/", u)})
        rev = kw.get("revision") or (pins[0] if len(pins) == 1 else pins or None)
        local = [u for u in urls if "://" not in u and os.path.isfile(u)]
        if not rev and local and len(local) == len(urls):  # local files are pinned by their content
            import hashlib
            rev = ["sha256:" + hashlib.sha256(open(u, "rb").read()).hexdigest() for u in local]
            rev = rev[0] if len(rev) == 1 else rev
        hub = t.config.dataset_path not in ("json", "parquet", "csv", "text")
        out[name] = {"dataset_path": t.config.dataset_path, "revision": rev,
                     "pinned": bool(rev) or not (hub or urls),
                     "splits": {k: {"rows": len(v), "fingerprint": getattr(v, "_fingerprint", None)}
                                for k, v in (t.dataset or {}).items()}}
    return out


def run_task(lm, info, spec, a, tm):
    import lm_eval

    t0 = time.perf_counter()
    sel = smoke_selection(spec, tm) if a.split == "smoke" else {}
    record = {"benchmark": spec["benchmark"], "task": spec["task"], "split": a.split, "model_key": a.key,
              "model": info, "tools": "none (native)", "selection": sel,
              }
    if spec.get("requires_code_execution") and not a.allow_code_execution:
        record.update(status="not-run", reason="scoring executes model-generated code; needs --allow-code-execution")
        return record, None
    record["dataset_revision"] = dataset_revision(spec, tm)
    unpinned = [k for k, v in record["dataset_revision"].items() if not v["pinned"]]
    if unpinned:
        record.update(status="refused", reason=f"dataset not pinned to a revision: {unpinned}")
        return record, None
    before = dict(getattr(lm, "stats", None).__dict__) if hasattr(lm, "stats") else None
    out = lm_eval.simple_evaluate(model=lm, tasks=[spec["task"]], task_manager=tm, log_samples=True,
                                  bootstrap_iters=1000, confirm_run_unsafe_code=a.allow_code_execution,
                                  random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                                  fewshot_random_seed=1234, **sel)
    samples = [dict(s, task=name) for name, ss in out["samples"].items() for s in ss]
    os.makedirs(os.path.join(ARTIFACTS, a.split, a.key), exist_ok=True)
    spath = os.path.join(ARTIFACTS, a.split, a.key, spec["task"] + ".samples.jsonl")
    with open(spath, "w") as f:
        for s in samples:
            f.write(json.dumps(s, default=str, sort_keys=True) + "\n")
    stats = lm.stats.as_dict() if hasattr(lm, "stats") else None
    record.update(
        status="ok",
        results=out["results"], n_samples=out.get("n-samples"), n_shot=out.get("n-shot"),
        versions=out.get("versions"), configs=out.get("configs"),
        answer_format_failure=format_failures(samples),
        answer_expressible=expressible(lm, samples) if spec.get("benchmark") != "TinyStories" else None,
        unk_continuation=getattr(lm, "unk_continuation", None),
        samples_file=os.path.relpath(spath, ARTIFACTS), samples_sha256=sha256(spath),
        wall_seconds=time.perf_counter() - t0, adapter_stats_cumulative=stats, adapter_stats_before=before,
        peak_rss_bytes_process=peak_rss_bytes(),
    )
    return record, out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["qlm", "hf", "backend"], required=True)
    p.add_argument("--loader", help="backend: FILE.py:FUNCTION returning a backend for --checkpoint (research code)")
    p.add_argument("--checkpoint", help="qlm: a published name or a checkpoint directory")
    p.add_argument("--pretrained"), p.add_argument("--revision")
    p.add_argument("--device", default="cpu"), p.add_argument("--dtype", default="float32")
    p.add_argument("--batch-size", default=1, type=int)
    p.add_argument("--key", required=True, help="the registry key of the model (results directory name)")
    p.add_argument("--suite", default=os.path.join(HERE, "suites", "v0.1.json"))
    p.add_argument("--split", choices=["smoke", "full"], default="smoke")
    p.add_argument("--tasks", help="comma-separated subset of the suite's tasks")
    p.add_argument("--extra", action="store_true", help="also run the suite's second external benchmarks")
    p.add_argument("--max-gen-toks", default=256, type=int)
    p.add_argument("--allow-code-execution", action="store_true")
    p.add_argument("--boundaries", default="sentences", choices=["sentences", "none"],
                   help="qlm: END after each sentence (default, as in training) or the whole text as one sentence")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    a = p.parse_args(argv)

    from lm_eval.tasks import TaskManager
    import lm_eval

    suite = json.load(open(a.suite))
    specs = suite["tasks"] + (suite.get("second_external", []) if a.extra else [])
    if a.tasks:  # named tasks come from either list, and a name the suite does not have is an error
        every = suite["tasks"] + suite.get("second_external", []) + suite.get("diagnostics", [])
        want = a.tasks.split(",")
        unknown = [t for t in want if t not in {s["task"] for s in every}]
        if unknown:
            raise SystemExit(f"tasks not in the suite: {unknown}")
        specs = [s for s in every if s["task"] in want]
    tm = TaskManager(include_path=TASKS)
    lm, info = make_model(a)
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "lm_eval": lm_eval.__version__,
           "benchmarks_git": git_head(), "suite": suite["suite"], "suite_sha256": sha256(a.suite),
           "load_average": os.getloadavg(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for spec in specs:
        try:
            rec, _ = run_task(lm, info, spec, a, tm)
        except Exception as e:  # recorded, never dropped
            rec = {"benchmark": spec["benchmark"], "task": spec["task"], "split": a.split, "model_key": a.key,
                   "model": info, "status": "failed", "error": f"{type(e).__name__}: {e}"}
        rec["environment"] = env
        d = os.path.join(a.out, a.split, a.key)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, spec["task"] + ".json"), "w") as f:
            f.write(portable(json.dumps(rec, indent=1, default=str, sort_keys=True)))
        print(f"{a.key} {spec['task']}: {rec['status']}", headline(rec, spec), flush=True)


def headline(rec, spec):
    if rec.get("status") != "ok":
        return rec.get("reason") or rec.get("error", "")
    res = rec["results"].get(spec["task"], {})
    m = spec["metric"]
    return {k: v for k, v in res.items() if k.split(",")[0] in (m.split(",")[0],) or k == m}


if __name__ == "__main__":
    main()
