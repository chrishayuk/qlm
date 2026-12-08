"""Context use: does a model's answer depend on the passage it was given?

For each document of a log-likelihood task, the gold continuation (and, for multiple choice, every choice) is scored
twice: after the document's own context, and after the context of another document (a fixed derangement: document
i takes the context of document i+1 of the selection). Reported per task:

Two swaps: ``all`` replaces the whole context; ``earlier`` keeps the context's last sentence and replaces only the
sentences before it (with the other document's, its own last sentence removed), which isolates use of earlier
sentences.

- ``gain_nats``: mean of log p(gold | own context) - log p(gold | other context). Zero means the passage does not
  move the model towards the right answer; positive means it does.
- ``decision_change``: for multiple choice, the share of documents whose chosen answer changes when the context is
  swapped. Zero means the choice is fixed whatever the passage.
- ``acc_own`` / ``acc_other``: accuracy with each context (multiple choice), and ``n_scored`` / ``n_skipped`` (documents
  whose gold continuation the model cannot write: out of vocabulary for QLM).

It uses only ``lm.loglikelihood``, so it is the same measurement for QLM and the reference models.

    .venv/bin/python -m qlm_bench.context --model qlm --checkpoint fr --key qlm-fr --n 200
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ["pinned_lambada_openai", "pinned_arc_easy", "qlm_prontoqa", "qlm_clutrr"]


def documents(task, n):
    """The first ``n`` documents' requests, grouped: [(context, [continuations], gold index or None)]."""
    task.build_all_requests(limit=n, rank=0, world_size=1)
    by = {}
    for inst in task.instances:
        by.setdefault(inst.doc_id, []).append(inst)
    out = []
    for doc_id in sorted(by):
        insts = sorted(by[doc_id], key=lambda r: r.idx)
        ctx = insts[0].args[0]
        conts = [r.args[1] for r in insts]
        gold = None if len(conts) == 1 else task.doc_to_target(insts[0].doc)
        if isinstance(gold, str):
            gold = conts.index(gold) if gold in conts else int(gold)
        out.append((ctx, conts, gold))
    return out


LAST = __import__("re").compile(r"(?s)^(.*[.!?][\"']?\s+)(\S.*)$")


def split_last(ctx):
    """(earlier sentences, last sentence) of a context; earlier is "" when there is one sentence."""
    m = LAST.match(ctx)
    return (m.group(1), m.group(2)) if m else ("", ctx)


def swapped(docs, i, swap):
    other = docs[(i + 1) % len(docs)][0]
    if swap == "all":
        return other
    return split_last(other)[0] + split_last(docs[i][0])[1]


def measure(lm, docs, swap="all"):
    from lm_eval.api.instance import Instance

    reqs, where = [], []
    for i, (ctx, conts, _) in enumerate(docs):
        if swap == "earlier" and not split_last(ctx)[0]:
            continue  # one sentence: nothing earlier to swap
        other = swapped(docs, i, swap)
        for c in conts:
            for which, x in (("own", ctx), ("other", other)):
                reqs.append(Instance("loglikelihood", None, (x, c), len(reqs)))
                where.append((i, which))
    res = lm.loglikelihood(reqs)
    scores = {}
    for (i, which), (lp, _) in zip(where, res):
        scores.setdefault((i, which), []).append(lp)
    gains, changes, acc_own, acc_other, skipped = [], [], [], [], 0
    for i, (_, conts, gold) in enumerate(docs):
        if (i, "own") not in scores:
            continue
        own, oth = np.array(scores[i, "own"]), np.array(scores[i, "other"])
        g = 0 if gold is None else gold
        if not (math.isfinite(own[g]) and math.isfinite(oth[g])):
            skipped += 1
            continue
        gains.append(own[g] - oth[g])
        if gold is not None:
            a, b = int(np.argmax(own)), int(np.argmax(oth))
            changes.append(a != b)
            acc_own.append(a == gold)
            acc_other.append(b == gold)
    se = float(np.std(gains, ddof=1) / math.sqrt(len(gains))) if len(gains) > 1 else None
    out = {"swap": swap, "n_documents": len(docs), "n_scored": len(gains), "n_skipped": skipped,
           "gain_nats": float(np.mean(gains)) if gains else None, "gain_se": se}
    if changes:
        out.update(decision_change=float(np.mean(changes)), acc_own=float(np.mean(acc_own)),
                   acc_other=float(np.mean(acc_other)))
    return out


def main(argv=None):
    from lm_eval.tasks import TaskManager

    from .run import make_model, portable

    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["qlm", "hf", "backend"], required=True)
    p.add_argument("--loader", help="backend: FILE.py:FUNCTION (research code)")
    p.add_argument("--checkpoint"), p.add_argument("--pretrained"), p.add_argument("--revision")
    p.add_argument("--device", default="cpu"), p.add_argument("--dtype", default="float32")
    p.add_argument("--batch-size", default=1, type=int), p.add_argument("--max-gen-toks", default=256, type=int)
    p.add_argument("--key", required=True), p.add_argument("--n", type=int, default=200)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--boundaries", default="sentences", choices=["sentences", "none"])
    a = p.parse_args(argv)
    tm = TaskManager(include_path=os.path.join(HERE, "tasks"))
    lm, info = make_model(a)
    rec = {"diagnostic": "context-use/1", "model_key": a.key, "model": info, "n": a.n, "tasks": {},
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for name in a.tasks.split(","):
        task = tm.load([name])["tasks"][name]
        t0 = time.perf_counter()
        docs = documents(task, a.n)
        rec["tasks"][name] = {sw: measure(lm, docs, sw) for sw in ("all", "earlier")}
        rec["tasks"][name]["seconds"] = time.perf_counter() - t0
        print(a.key, name, {sw: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                            for sw, r in rec["tasks"][name].items() if sw != "seconds"}, flush=True)
    d = os.path.join(HERE, "results", "diagnostics", "context-use")
    os.makedirs(d, exist_ok=True)
    suffix = "" if a.boundaries == "sentences" else "@boundaries-none"
    with open(os.path.join(d, a.key + suffix + ".json"), "w") as f:
        f.write(portable(json.dumps(rec, indent=1, sort_keys=True, default=str)))


if __name__ == "__main__":
    main()
