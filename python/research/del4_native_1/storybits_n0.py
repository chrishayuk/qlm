"""Measurement (1): known-word story bits on delivery's 430-story development population, for checkpoints
with different vocabularies. Evaluation only; nothing is fitted on this population.

Protocol (delivery, DEL4-native-1-evaluation/README.md; scorer del3/native/b1m-qual/storybits.py):
- start a session per story with capacity len + 8;
- score each target before pushing it as observed;
- exclude unknown targets from the loss only;
- report 2 ** pooled mean bits as perplexity.

The population's targets are B2Y token ids. Each is mapped by its word into the scored checkpoint's
vocabulary, and the sentence end goes to that checkpoint's END. A word outside the checkpoint's vocabulary
becomes its <unk> in the history and is excluded from its loss. Comparison rows are those known to every
scored checkpoint, so the rows are identical across checkpoints.

    python3 -B storybits_n0.py PKG_PYTHON_DIR NAME=CHECKPOINT_DIR OUT.npz
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

POPULATION = Path.home() / "chris-source/qlm-archive/experiments/delivery-2026-12-12/records/DEL3-B1M-stories.npz"
SOURCE_VOCAB = Path.home() / "chris-source/qlm-model-history/DEL3-B2Y/weights/vocab.txt"
SOURCE_END = 8525
UNKNOWN = "<unk>"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_words():
    words = SOURCE_VOCAB.read_text().split("\n")
    if words[-1] == "":
        words = words[:-1]
    if len(words) != SOURCE_END:
        raise ValueError(f"source vocabulary has {len(words)} words, expected {SOURCE_END}")
    return words


def mapping(source, target_vocab):
    """Source id -> (target id, known). END maps to the target's END; unknown words map to its <unk>."""
    wid = {w: i for i, w in enumerate(target_vocab)}
    end, unk = len(target_vocab), wid.get(UNKNOWN)
    out = np.empty(SOURCE_END + 1, dtype=np.int64)
    known = np.zeros(SOURCE_END + 1, dtype=bool)
    for i, w in enumerate(source):
        if w in wid and w != UNKNOWN:
            out[i], known[i] = wid[w], True
        else:
            if unk is None:
                raise ValueError(f"{w!r} is outside the vocabulary and there is no {UNKNOWN}")
            out[i] = unk
    out[SOURCE_END], known[SOURCE_END] = end, True
    return out, known


def score(qlm, ckpt, R, source, base_only=False):
    model = qlm.load(str(ckpt))
    # A checkpoint with a composition is scored through it, as delivery's protocol does. A base-only checkpoint
    # (native-0a) has no composition, so it uses the base model's story session: one token at a time across
    # sentences. Without story memory, each sentence gets the block's own distribution.
    # base_only scores a composed checkpoint's base model alone (its story session): the control that the
    # added sections leave the base untouched.
    composed = model.composition is not None and not base_only
    open_session = model.session if composed else model.engine.story_session
    vocab = Path(ckpt, "vocab.txt").read_text().split("\n")
    vocab = vocab[:-1] if vocab[-1] == "" else vocab
    to_target, known_word = mapping(source, vocab)
    doc, pos, tgt = R["doc"], R["pos"], R["target"]
    logp = np.full(len(doc), np.nan)
    t0 = time.time()
    for d in np.unique(doc):
        ix = np.where(doc == d)[0]
        ix = ix[np.argsort(pos[ix])]
        xs = [int(to_target[t]) for t in tgt[ix]]
        s = open_session(len(xs) + 8)
        for j, t in zip(ix, xs):
            l2 = np.asarray(s.next_log_probs(), float) / math.log(2)
            logp[j] = l2[t]
            s.push(t, "observed")
    known = known_word[tgt] & ~R["unknown"].astype(bool)
    return logp, known, time.time() - t0, "composed session" if composed else "base story_session"


def run(package, checkpoints, out, base_only=()):
    sys.path.insert(0, str(package))
    import qlm
    R = np.load(POPULATION)
    source = source_words()
    rows, logps, info = {}, {}, {}
    for name, ckpt in checkpoints:
        logp, known, wall, session_kind = score(qlm, ckpt, R, source, name in base_only)
        finite = known & np.isfinite(logp)
        logps[name], rows[name] = logp, finite
        info[name] = dict(checkpoint=str(ckpt), checkpoint_id=json.loads(Path(ckpt, "manifest.json").read_text())["checkpoint_id"],
                          manifest_sha256=sha256(Path(ckpt, "manifest.json")), wall_s=round(wall, 1),
                          session=session_kind,
                          own_known_rows=int(finite.sum()),
                          own_bits=float(-logp[finite].mean()))
        print(json.dumps({name: info[name]}), flush=True)
    common = np.logical_and.reduce(list(rows.values()))
    for name in info:
        b = float(-logps[name][common].mean())
        info[name].update(common_bits=b, common_perplexity=2 ** b)
    report = dict(engine=qlm.ENGINE_REVISION, engine_so_sha256=sha256(Path(package) / "qlm/_engine.abi3.so"),
                  population=str(POPULATION), population_sha256=sha256(POPULATION),
                  positions=int(len(R["doc"])), stories=int(len(np.unique(R["doc"]))),
                  common_rows=int(common.sum()), excluded_rows=int((~common).sum()), checkpoints=info)
    np.savez_compressed(out, common=common, **{f"logp2_{k}": v for k, v in logps.items()})
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("checkpoint", nargs="+", help="NAME=CHECKPOINT_DIR")
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-only", action="append", default=[], metavar="NAME",
                        help="score this checkpoint's base model alone, without its composition")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    pairs = [(c.split("=", 1)[0], Path(c.split("=", 1)[1])) for c in args.checkpoint]
    unknown = set(args.base_only) - {n for n, _ in pairs}
    if unknown:
        raise SystemExit(f"--base-only names no checkpoint: {sorted(unknown)}")
    run(args.package, pairs, args.out, set(args.base_only))
