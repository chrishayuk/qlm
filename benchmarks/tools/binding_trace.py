"""EXTERNAL COMPARATOR (labelled; never feeds a QLM model): how does a transformer bind an entity to a place?

Items use BIND-T's DEV pools and the dev templates of q-lm v6/arch001.py (LOC: "{A} sat in the {X}. {B} sat in the {Y}.
{A} slept in the"), never BIND-T's sealed items. Per layer (heads averaged, and the best head), it reports:
  write:  at each place token, attention to its OWN sentence's name minus the OTHER sentence's name
          (is the entity written into the place's state: a contextual key?)
  read:   at the answer position, attention to the gold place minus the foil place, and to the queried name's earlier
          mention minus the other name's
Aggregates only. Usage: python tools/binding_trace.py --pretrained Qwen/Qwen3-0.6B-Base --revision SHA [--n 80]
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--pretrained", required=True), ap.add_argument("--revision", required=True)
ap.add_argument("--n", type=int, default=80), ap.add_argument("--device", default="mps")
ap.add_argument("--out", required=True)
A = ap.parse_args()
pools = json.load(open(os.path.expanduser("~/chris-source/qlm-bench-artifacts/sealed/bind-t/pools.json")))["dev"]
tok = AutoTokenizer.from_pretrained(A.pretrained, revision=A.revision)
model = AutoModelForCausalLM.from_pretrained(A.pretrained, revision=A.revision, attn_implementation="eager",
                                             torch_dtype=torch.float32).to(A.device).eval()
rng = np.random.default_rng(7)


def span(ids_off, text, start, word):
    """token indices covering text[start:start+len(word)]"""
    end = start + len(word)
    return [i for i, (a, b) in enumerate(ids_off) if a < end and b > start]


rows = []
for k in range(A.n):
    a, b = [w.capitalize() for w in rng.choice(pools["names"], 2, replace=False)]
    x, y = rng.choice(pools["places"], 2, replace=False)
    for q, gold, foil in ((a, x, y), (b, y, x)):
        s1, s2 = f"{a} sat in the {x}.", f"{b} sat in the {y}."
        text = f"{s1} {s2} {q} slept in the"
        enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
        off = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            att = model(**{k_: v.to(A.device) for k_, v in enc.items()}, output_attentions=True).attentions
        att = torch.stack([t[0] for t in att]).float().cpu().numpy()  # layers x heads x T x T
        o2 = len(s1) + 1
        pos = {"A": span(off, text, 0, a), "X": span(off, text, len(f"{a} sat in the "), x),
               "B": span(off, text, o2, b), "Y": span(off, text, o2 + len(f"{b} sat in the "), y)}
        last = att.shape[-1] - 1
        m = lambda i, js: att[:, :, i, js].sum(-1)  # noqa: E731  layers x heads
        # write: at the last token of each place, own name minus other name
        wx = m(pos["X"][-1], pos["A"]) - m(pos["X"][-1], pos["B"])
        wy = m(pos["Y"][-1], pos["B"]) - m(pos["Y"][-1], pos["A"])
        g, f = ("X", "Y") if gold == x else ("Y", "X")
        qn, on = ("A", "B") if q == a else ("B", "A")
        rows.append({"write": (wx + wy) / 2, "read_place": m(last, pos[g]) - m(last, pos[f]),
                     "read_name": m(last, pos[qn]) - m(last, pos[on])})
out = {}
for key in ("write", "read_place", "read_name"):
    S = np.stack([r[key] for r in rows])  # items x layers x heads
    mean = S.mean(0)
    best = mean.argmax(1)
    out[key] = {"layer_mean": mean.mean(1).round(4).tolist(),
                "best_head": [{"head": int(h), "mean": round(float(mean[l, h]), 4),
                               "se": round(float(S[:, l, h].std(ddof=1) / np.sqrt(len(S))), 4)} for l, h in enumerate(best)]}
json.dump({"model": A.pretrained, "revision": A.revision, "n_items": len(rows), **out}, open(A.out, "w"), indent=1)
for key in out:
    bh = out[key]["best_head"]
    top = sorted(range(len(bh)), key=lambda l: -bh[l]["mean"])[:4]
    print(key, "top layers (layer:head mean):", ", ".join(f"L{l}:h{bh[l]['head']} {bh[l]['mean']:+.3f}" for l in top))
