"""E-control on a composed native checkpoint: a ControlEdge (qlm.observe, #241) against an unedited twin.

Declared before running (ZERO-POINT addendum): every later prediction is bit-identical to the twin's, the edit
is recorded once, and refusals are equal (none expected). Text and parameters are fixed.

Per story, for the first N_STORIES of delivery's dev stories (the storybits population and mapping):
- push the first half of the story into both sessions (observed);
- apply ControlEdge(first Token node, second Token node) to one session;
- push the rest into both, comparing next_log_probs bit for bit and each push's value.

    python3 -B econtrol_n0.py PKG CKPT OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import storybits_n0 as sb

N_STORIES = 24


def run_story(qlm, E, model, xs):
    s, twin = model.session(len(xs) + 8), model.session(len(xs) + 8)
    half = max(2, len(xs) // 2)
    for t in xs[:half]:
        s.push(int(t), "observed")
        twin.push(int(t), "observed")
    toks = s.graph().nodes_of("token")
    s.apply_graph_edit(E.ControlEdge(toks[0], toks[1]))
    edits = s.record()[E.GRAPH_EDITS_KEY]
    same, compared = True, 0
    for t in xs[half:]:
        a, b = np.asarray(s.next_log_probs(), float), np.asarray(twin.next_log_probs(), float)
        same &= bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
        same &= s.push(int(t), "observed") == twin.push(int(t), "observed")
        compared += 1
    return dict(positions_compared=compared, bit_identical=same, edits_recorded=len(edits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("package", "ckpt", "out"):
        p.add_argument(a, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.package))
    import qlm
    import qlm.observe as E
    model = qlm.load(str(a.ckpt))
    vocab = Path(a.ckpt, "vocab.txt").read_text().split("\n")
    vocab = vocab[:-1] if vocab[-1] == "" else vocab
    to_target, _ = sb.mapping(sb.source_words(), vocab)
    R = np.load(sb.POPULATION)
    doc, pos, tgt = R["doc"], R["pos"], R["target"]
    stories = []
    for d in np.unique(doc)[:N_STORIES]:
        ix = np.where(doc == d)[0]
        ix = ix[np.argsort(pos[ix])]
        stories.append([int(to_target[t]) for t in tgt[ix]])
    rows = [run_story(qlm, E, model, xs) for xs in stories]
    result = dict(engine=qlm.ENGINE_REVISION,
                  checkpoint_id=json.loads(Path(a.ckpt, "manifest.json").read_text())["checkpoint_id"],
                  population=str(sb.POPULATION), population_sha256=sb.sha256(sb.POPULATION), stories=len(rows),
                  positions_compared=sum(r["positions_compared"] for r in rows),
                  all_bit_identical=all(r["bit_identical"] for r in rows),
                  edits_recorded_each=sorted({r["edits_recorded"] for r in rows}), per_story=rows)
    result["passed"] = result["all_bit_identical"] and result["edits_recorded_each"] == [1]
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_story"}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
