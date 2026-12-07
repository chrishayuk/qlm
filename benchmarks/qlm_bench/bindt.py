"""BIND-T: entity binding and one-step composition, a SEALED transfer set (generator and items outside git, in
$QLM_BENCH_ARTIFACTS/sealed/bind-t; their sha256 is recorded in benchmarks/ISOLATION.md). Aggregates only.

    .venv/bin/python -m qlm_bench.bindt --key KEY --model qlm|hf|backend [--checkpoint ..] [--loader ..] [--pretrained ..]

Each item is a cloze ("... Tim is in the") scored over two options by log-likelihood. Every item has a twin with the
same options asking about the other entity (COPY: the other passage), so a model that ignores who is asked scores
exactly 50% per pair. Reported per class and distance: accuracy, pair accuracy (both twins right), mean margin
log p(gold) - log p(foil) in nats with its standard error.
"""
import argparse
import collections
import hashlib
import json
import math
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get("QLM_BENCH_ARTIFACTS") or os.path.expanduser("~/chris-source/qlm-bench-artifacts")
SET = os.environ.get("BIND_SET", "bind-t")  # bind-t (historical) or bind-c (fresh confirmation)
ITEMS = os.path.join(ART, "sealed", SET, "items.jsonl")


def score(lm, items):
    from lm_eval.api.instance import Instance

    reqs = [Instance("loglikelihood", {}, (it["context"], " " + o), k)
            for it in items for k, o in enumerate(it["options"])]
    lls = [x[0] for x in lm.loglikelihood(reqs)]
    out, j = [], 0
    for it in items:
        lp = lls[j:j + len(it["options"])]
        j += len(it["options"])
        g = it["gold"]
        foil = max(v for k, v in enumerate(lp) if k != g)
        out.append({"id": it["id"], "pair": it["pair"], "cls": it["cls"], "dist": it["dist"], "distractor": it["distractor"],
                    "correct": lp[g] > foil, "margin": lp[g] - foil})
    return out


def aggregate(rows):
    def summ(rs):
        m = [r["margin"] for r in rs if math.isfinite(r["margin"])]
        pairs = collections.defaultdict(list)
        for r in rs:
            pairs[r["pair"]].append(r["correct"])
        mu = sum(m) / len(m) if m else None
        se = (math.sqrt(sum((x - mu) ** 2 for x in m) / (len(m) - 1) / len(m)) if len(m) > 1 else None)
        return {"n": len(rs), "acc": sum(r["correct"] for r in rs) / len(rs),
                "pair_acc": sum(all(v) for v in pairs.values()) / len(pairs), "margin": mu, "margin_se": se,
                "nonfinite": len(rs) - len(m)}
    cells = collections.defaultdict(list)
    for r in rows:
        cells[f"{r['cls']}@{r['dist']}"].append(r)
        cells[r["cls"]].append(r)
        cells[f"{r['cls']}+distractor" if r["distractor"] else f"{r['cls']}-distractor"].append(r)
    return {k: summ(v) for k, v in sorted(cells.items())}


def main():
    from .run import make_model

    p = argparse.ArgumentParser()
    p.add_argument("--key", required=True)
    p.add_argument("--model", choices=["qlm", "hf", "backend"], required=True)
    p.add_argument("--checkpoint"), p.add_argument("--loader"), p.add_argument("--pretrained"), p.add_argument("--revision")
    p.add_argument("--device", default="cpu"), p.add_argument("--dtype", default="float32")
    p.add_argument("--batch-size", default=1, type=int), p.add_argument("--max-gen-toks", default=256, type=int)
    p.add_argument("--boundaries", default="sentences", choices=["sentences", "none"])
    p.add_argument("--items", default=ITEMS)
    a = p.parse_args()
    items = [json.loads(line) for line in open(a.items)]
    lm, info = make_model(a)
    rows = score(lm, items)
    rec = {"diagnostic": SET + "/1", "model_key": a.key, "model": info,
           "items_sha256": hashlib.sha256(open(a.items, "rb").read()).hexdigest(), "cells": aggregate(rows)}
    d = os.path.join(HERE, "results", "diagnostics", SET)
    os.makedirs(d, exist_ok=True)
    json.dump(rec, open(os.path.join(d, a.key + ".json"), "w"), indent=1, sort_keys=True)
    os.makedirs(os.path.join(ART, SET), exist_ok=True)
    with open(os.path.join(ART, SET, a.key + ".rows.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    for k in ("COPY", "LOC", "UPD", "CARRY", "ATTR", "ORDER"):
        c = rec["cells"].get(k)
        if c:
            print(f"{a.key} {k}: acc {c['acc']:.3f} pair {c['pair_acc']:.3f} margin {c['margin']:.2f} ± {c['margin_se']:.2f}")


if __name__ == "__main__":
    main()
