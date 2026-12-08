"""A candidate against a baseline, aggregates only (safe to send to a training session, ISOLATION.md).

    .venv/bin/python -m qlm_bench.compare CANDIDATE_KEY BASELINE_KEY   # results/candidates/CANDIDATE-vs-BASELINE.{json,md}

- smoke suite: each primary metric, candidate and baseline;
- context use (n=200): earlier-sentence and whole-context gains with standard errors, CLUTRR decision change;
- full LAMBADA and ARC-Easy: accuracy, and the PAIRED difference over the same items (mean and standard error of
  candidate minus baseline correctness), read from the item-level samples outside git; items are never written;
- throughput from the adapter (tokens per second, smoke run).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get("QLM_BENCH_ARTIFACTS") or os.path.expanduser("~/chris-source/qlm-bench-artifacts")
R = os.path.join(HERE, "results")


def load(*p):
    try:
        return json.load(open(os.path.join(*p)))
    except (OSError, ValueError):
        return None


def smoke(key):
    suite = json.load(open(os.path.join(HERE, "suites", "v0.1.json")))
    from .scorecard import primary

    out = {}
    for s in suite["tasks"] + suite["second_external"]:
        rec = load(R, "smoke", key, s["task"] + ".json")
        out[s["benchmark"]] = primary(rec, s)[0] if rec and rec.get("status") == "ok" else None
    rec = load(R, "smoke", key, "qlm_tinystories.json") or {}
    st = rec.get("adapter_stats_cumulative") or {}
    out["tokens_per_second"] = st.get("tokens_per_second")
    out["generated_tokens_per_second"] = st.get("generated_tokens_per_second")
    return out


def context(key):
    rec = load(R, "diagnostics", "context-use", key + ".json")
    if not rec:
        return None
    return {t: {sw: {k: v[sw].get(k) for k in ("gain_nats", "gain_se", "decision_change", "acc_own", "n_scored")}
                for sw in ("all", "earlier")} for t, v in rec["tasks"].items()}


def correctness(key, task):
    path = os.path.join(ART, "full", key, task + ".samples.jsonl")
    if not os.path.isfile(path):
        return None
    out = {}
    for line in open(path):
        s = json.loads(line)
        out[s["doc_id"]] = float(s.get("acc", 0.0))
    return out


def paired(cand, base, task):
    a, b = correctness(cand, task), correctness(base, task)
    if not a or not b:
        return None
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids])
    return {"n": len(ids), "candidate": float(np.mean([a[i] for i in ids])), "baseline": float(np.mean([b[i] for i in ids])),
            "difference": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None,
            "candidate_only_right": int((d > 0).sum()), "baseline_only_right": int((d < 0).sum())}


def main(argv=None):
    cand, base = (argv or sys.argv[1:])[:2]
    rep = {"candidate": cand, "baseline": base, "smoke": {"candidate": smoke(cand), "baseline": smoke(base)},
           "context_use": {"candidate": context(cand), "baseline": context(base)},
           "full_paired": {t: paired(cand, base, t) for t in ("pinned_lambada_openai", "pinned_arc_easy", "qlm_babi_where_1",
                                                               "qlm_babi_where_2", "qlm_babi_where_3")}}
    d = os.path.join(R, "candidates")
    os.makedirs(d, exist_ok=True)
    json.dump(rep, open(os.path.join(d, f"{cand}-vs-{base}.json"), "w"), indent=1, sort_keys=True)
    f = lambda v: "·" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    from .scorecard import label

    suite = json.load(open(os.path.join(HERE, "suites", "v0.1.json")))
    names = {s["benchmark"]: label(s) for s in suite["tasks"] + suite["second_external"]}
    L = [f"# {cand} against {base} (aggregates only)", "", "| smoke | candidate | baseline |", "|---|---|---|"]
    for k in rep["smoke"]["candidate"]:
        L.append(f"| {names.get(k, k)} | {f(rep['smoke']['candidate'][k])} | {f(rep['smoke']['baseline'][k])} |")
    L += ["", "| context use (earlier sentences swapped) | candidate gain ± se | baseline gain ± se | candidate / baseline decision change |",
          "|---|---|---|---|"]
    cc, bc = rep["context_use"]["candidate"] or {}, rep["context_use"]["baseline"] or {}
    for t in sorted(set(cc) | set(bc)):
        c, b = (cc.get(t) or {}).get("earlier", {}), (bc.get(t) or {}).get("earlier", {})
        L.append(f"| {t} | {f(c.get('gain_nats'))} ± {f(c.get('gain_se'))} | {f(b.get('gain_nats'))} ± {f(b.get('gain_se'))} | "
                 f"{f(c.get('decision_change'))} / {f(b.get('decision_change'))} |")
    L += ["", "| full split, paired | n | candidate | baseline | difference ± se |", "|---|---|---|---|---|"]
    for t, p in rep["full_paired"].items():
        if p:
            L.append(f"| {label(t)} | {p['n']} | {f(p['candidate'])} | {f(p['baseline'])} | {f(p['difference'])} ± {f(p['se'])} |")
        else:
            L.append(f"| {label(t)} | missing | | | |")
    open(os.path.join(d, f"{cand}-vs-{base}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
