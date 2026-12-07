"""Fresh arithmetic confirmation data: the EleutherAI/arithmetic item distribution (operands uniform in [0, 10^n),
"What is a plus/minus/times b?", single-digit "(a o b) o c" over + - *), drawn with a new seed and with every item
whose context occurs in the public set removed. For confirming a result after a test-informed change; never for
selection. Writes data/fresh/arithmetic-s{SEED}.jsonl (fields: task, context, completion) and the task YAMLs.
    python3 scripts/make_fresh_arithmetic.py SEED N_PER_TASK"""
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = {"2da": (2, "plus"), "2ds": (2, "minus"), "2dm": (2, "times"), "3da": (3, "plus"), "3ds": (3, "minus"),
         "4da": (4, "plus"), "4ds": (4, "minus"), "5da": (5, "plus"), "5ds": (5, "minus"), "1dc": None}


def public_contexts():
    out = set()
    for f in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--EleutherAI--arithmetic/snapshots/*/data/*.jsonl")):
        for line in open(f):
            c = json.loads(line)["context"]
            out.add(c.strip().replace("\n\n", "\n").replace("Q:", "Question:").replace("A:", "Answer:"))
    return out


def item(rng, t):
    if TASKS[t] is None:
        a, b, c = (rng.randrange(10) for _ in range(3))
        o1, o2 = rng.choice("+-*"), rng.choice("+-*")
        v = eval(f"({a} {o1} {b}) {o2} {c}")
        return f"Question: What is ({a} {o1} {b}) {o2} {c}?\nAnswer:", f" {v}"
    n, w = TASKS[t]
    a, b = rng.randrange(10 ** n), rng.randrange(10 ** n)
    v = a + b if w == "plus" else a - b if w == "minus" else a * b
    return f"Question: What is {a} {w} {b}?\nAnswer:", f" {v}"


def main(seed, n):
    rng = random.Random(seed)
    pub = public_contexts()
    assert len(pub) > 15000, "public set not found in the HF cache"
    rows, seen, dropped = [], set(), 0
    for t in TASKS:
        k = 0
        while k < n:
            c, a = item(rng, t)
            if c in pub or c in seen:
                dropped += 1
                continue
            seen.add(c); rows.append({"task": t, "context": c, "completion": a}); k += 1
    path = os.path.join(HERE, f"data/fresh/arithmetic-s{seed}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for t in TASKS:
        sub = os.path.join(HERE, f"data/fresh/arithmetic-s{seed}-{t}.jsonl")
        with open(sub, "w") as f:
            for r in rows:
                if r["task"] == t:
                    f.write(json.dumps(r) + "\n")
        open(os.path.join(HERE, f"tasks/fresh/fresh_arithmetic_s{seed}_{t}.yaml"), "w").write(
            f"# Fresh confirmation data (scripts/make_fresh_arithmetic.py {seed} {n}); same format and metric as pinned_arithmetic_{t}.\n"
            f"task: fresh_arithmetic_s{seed}_{t}\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    validation: {os.path.relpath(sub, HERE)}\n"
            "output_type: loglikelihood\nvalidation_split: validation\ntest_split: null\ndoc_to_text: \"{{context}}\"\n"
            "doc_to_target: \"{{completion}}\"\ntarget_delimiter: \"\"\nmetric_list:\n  - metric: acc\n    aggregation: mean\n"
            "    higher_is_better: true\nmetadata:\n  version: 1.0\n")
    open(os.path.join(HERE, f"tasks/fresh/fresh_arithmetic_s{seed}.yaml"), "w").write(
        f"group: fresh_arithmetic_s{seed}\ntask:\n" + "".join(f"  - fresh_arithmetic_s{seed}_{t}\n" for t in TASKS)
        + "metadata:\n  version: 1.0\n")
    print(len(rows), "items;", dropped, "redrawn (in the public set or duplicate);", path)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
