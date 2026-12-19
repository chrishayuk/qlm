"""CAP-OWN-001 dev on a composed native checkpoint: owners.py's rule, adapted to a Python session.

This is a zero point for language only, not a capability claim. The adaptation was declared to and approved
by the coordinator on 19 Dec:
- the CLI (`qlm run`, as in owners.py) runs no composed session, so this uses the checkpoint's Python
  composed session;
- decoding is greedy, at most 12 tokens (owners.py's max_tokens), stopping at END (ends=1);
- the first line of the decoded text, stripped, is compared with gold, as in owners.py.

Reported as owners.py does: individual/48, the j/j+2 pairing (the same asked name across the two orders), and
returns of the product or sum (x*y, x+y), against B2Y's recorded 0/48 with 28 product returns. dev.jsonl is
read as it is, and its sha is checked.

    python3 -B capown_n0.py PKG CKPT DEV_JSONL OUT.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DEV_SHA256 = "91e18a2ba54da8e2"  # prefix of CAP-OWN-001 dev.jsonl (PREREG 5a5d8b50)
MAX_TOKENS = 12


def prompt(row):
    return (f"Question: {row['first']} has {row['x']} apples. {row['second']} has {row['y']} apples. "
            f"How many apples does {row['who']} have?\nAnswer:")


def first_line(text):
    return text.split("\n")[0].strip()


def answer(model, end, text):
    ids = model.encode(text)
    s = model.session(len(ids) + MAX_TOKENS + 8)
    for t in ids:
        s.push(int(t), "observed")
    out = []
    for _ in range(MAX_TOKENS):
        t = int(np.argmax(np.asarray(s.next_log_probs(), float)))
        if t == end:
            break
        out.append(t)
        s.push(t, "statistical")
    return model.decode(out) if out else ""


def score(rows, texts):
    golds = [str(r["gold"]) for r in rows]
    ok = [first_line(t) == g for t, g in zip(texts, golds)]
    product = [first_line(t) == str(int(r["x"]) * int(r["y"])) for t, r in zip(texts, rows)]
    total = [first_line(t) == str(int(r["x"]) + int(r["y"])) for t, r in zip(texts, rows)]
    pairs = sum(ok[j] and ok[j + 2] for j in range(len(ok)) if j % 4 < 2)
    return dict(individual=sum(ok), cases=len(ok), pairs_j_j2=pairs, product_returns=sum(product),
                sum_returns=sum(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("package", "ckpt", "dev", "out"):
        p.add_argument(a, type=Path)
    a = p.parse_args()
    raw = a.dev.read_bytes()
    if not hashlib.sha256(raw).hexdigest().startswith(DEV_SHA256):
        raise SystemExit("dev.jsonl is not CAP-OWN-001 dev")
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    sys.path.insert(0, str(a.package))
    import qlm
    model = qlm.load(str(a.ckpt))
    vocab = Path(a.ckpt, "vocab.txt").read_text().split("\n")
    vocab = vocab[:-1] if vocab[-1] == "" else vocab
    if model.composition is None:
        raise SystemExit("not a composed checkpoint")
    if any(r["prompt"] != prompt(r) for r in rows):
        raise SystemExit("a dev prompt differs from owners.py's template")
    texts = [answer(model, len(vocab), r["prompt"]) for r in rows]
    result = dict(engine=qlm.ENGINE_REVISION, checkpoint_id=json.loads(Path(a.ckpt, "manifest.json").read_text())["checkpoint_id"],
                  dev_sha256=hashlib.sha256(raw).hexdigest(), **score(rows, texts),
                  gold_in_vocabulary=sum(str(r["gold"]) in vocab for r in rows),
                  answers=[dict(case=i, gold=str(r["gold"]), text=t) for i, (r, t) in enumerate(zip(rows, texts))],
                  comparator="B2Y: 0/48 individual, 28/48 product returns (CAP-OWN-001 PREREG, recorded 19 Dec)")
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "answers"}, indent=2))
