"""Lexical controls for the bAbI "where" forced-choice tasks, on the same items, with no model:
- last_for_subject: the last location in a sentence that mentions the question's subject (None if none);
- last_in_passage: the last location mentioned anywhere (recency);
- most_frequent: the location mentioned most often (ties: the later one).
A model that only reuses recent or frequent words should not beat these.

    .venv/bin/python -m qlm_bench.babi_controls        # results/diagnostics/babi-where-controls.json
"""
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "hf://datasets/Muennighoff/babi@1da25875bda08552be0dbb0ec4ee1d37c6f31667/babi_test.jsonl"
LOC = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def controls(doc):
    sents = [s for s in doc["passage"].lower().split("\n") if s.strip()]
    subj = re.findall(r"where (?:is|was) (?:the )?(\w+)", doc["question"].lower())
    subj = subj[0] if subj else None
    seq = [(i, w) for i, s in enumerate(sents) for w in re.findall(r"\w+", s) if w in LOC]
    last_for = next((w for i, s in reversed(list(enumerate(sents))) for w in reversed(re.findall(r"\w+", s))
                     if w in LOC and subj and subj in s.split()), None)
    last = seq[-1][1] if seq else None
    cnt = collections.Counter(w for _, w in seq)
    freq = max(cnt, key=lambda w: (cnt[w], max(i for i, x in seq if x == w))) if cnt else None
    return {"last_for_subject": last_for, "last_in_passage": last, "most_frequent": freq}


def main():
    from datasets import load_dataset

    ds = load_dataset("json", data_files={"test": URL}, split="test")
    out = {}
    for n in (1, 2, 3):
        docs = [d for d in ds if d["task"] == n]
        acc = collections.Counter()
        for d in docs:
            for k, v in controls(d).items():
                acc[k] += v == d["answer"]
        out[f"qlm_babi_where_{n}"] = {"n": len(docs), "chance": 1 / 6, **{k: v / len(docs) for k, v in acc.items()}}
        print(n, out[f"qlm_babi_where_{n}"])
    d = os.path.join(HERE, "results", "diagnostics")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "babi-where-controls.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
