"""GEN-E generation for native-0, with the registered decoding of delivery's native generator unchanged.

The decoding comes from del3/native/b2pre/gen_native.py and gen-prog-2026-12-13/geninst.py MODE gen, which
produced n7b/gene/N7c:
- the first 4 sentences of the opening are pushed as observed;
- 16 sentences are generated, each word pushed as statistical;
- each word is sampled at temperature .7 over the top 20, with default_rng([story, 0, 61]);
- a sentence is capped at 40 words (END forced), and a spelled word at 30 letters (end-of-word forced);
- a forced boundary consumes no random number.

Two differences from geninst, both needed to run a base-only checkpoint:
- A checkpoint without a composition (native-0a) runs in the base model's story session. It has no spell
  stage, so it never emits a spelling id.
- An opening word outside the checkpoint's vocabulary is pushed as its <unk>, and the count is recorded.

Records keep geninst's identity columns (story, sentence, id, logp, prule, rank, u, forced). The class and
mass columns are omitted: they depend on B2Y's vocabulary.

    python3 -B gen_n0.py PKG CKPT OPENINGS.txt FIRST N OUT --text-sha256 SHA --story-ids-sha256 SHA
"""
import argparse
from story_files import checked_stories
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SENTENCES, MAX_WORDS, MAX_LETTERS, OPENING = 16, 40, 30, 4
TEMPERATURE, TOP = .7, 20
UNKNOWN = "<unk>"
COLS = "story sentence id logp prule rank u forced".split()


def rule(lp):
    z = lp / TEMPERATURE
    k = np.partition(z, -TOP)[-TOP]
    z = np.where(z >= k, z, -np.inf)
    p = np.exp(z - z.max())
    return p / p.sum()


def openings(path, text_sha256, story_ids_sha256):
    path = Path(path)
    entry = dict(text=path.name, text_sha256=text_sha256, story_ids_sha256=story_ids_sha256)
    return dict(checked_stories(path.parent, entry, "openings"))


def generate(model, vocab, opening, story, composed):
    ix = {w: i for i, w in enumerate(vocab)}
    end = len(vocab)
    sp, eow = end + 1, end + 2
    session = model.session(4000) if composed else model.engine.story_session(4000)
    rng = np.random.default_rng([story, 0, 61])
    unknown, rec, gen = 0, [], []
    for line in opening[:OPENING]:
        for w in line.split(" "):
            t = ix.get(w)
            if t is None or w == UNKNOWN:
                unknown += t is None
                t = ix[UNKNOWN]
            session.push(t, "observed")
        session.push(end, "observed")
    for k in range(SENTENCES):
        words, cur = [], None
        while True:
            lp = np.maximum(np.asarray(session.next_log_probs(), float), -700.)
            a = lp - np.logaddexp.reduce(lp)
            q = rule(lp)
            forced = (cur is None and len(words) >= MAX_WORDS) or (cur is not None and len(cur) > MAX_LETTERS)
            u = -1. if forced else rng.random()
            if cur is None and len(words) >= MAX_WORDS:
                t = end
            elif cur is not None and len(cur) > MAX_LETTERS:
                t = eow
            else:
                t = int(min(np.searchsorted(np.cumsum(q), u), len(q) - 1))
            rec.append([story, k, t, a[t], q[t], (a > a[t]).sum(), u, int(forced)])
            session.push(t, "statistical")
            if cur is not None:
                if t == eow:
                    words.append(model.decode([sp] + cur + [eow]).strip())
                    cur = None
                else:
                    cur.append(t)
            elif composed and t == sp:
                cur = []
            elif t == end:
                break
            else:
                words.append(vocab[t])
        gen.append(" ".join(words))
    return gen, rec, unknown


def run(package, ckpt, openings_path, first, n, out, text_sha256, story_ids_sha256):
    sys.path.insert(0, str(package))
    import qlm
    model = qlm.load(str(ckpt))
    vocab = Path(ckpt, "vocab.txt").read_text().split("\n")
    vocab = vocab[:-1] if vocab[-1] == "" else vocab
    composed = model.composition is not None
    stories = openings(openings_path, text_sha256, story_ids_sha256)
    ids = list(stories)[first:first + n]
    rows, rec, unknown, refused = [], [], 0, {}
    for sid in ids:
        try:
            gen, r, u = generate(model, vocab, stories[sid], sid, composed)
        except ValueError as e:  # a typed refusal of the engine: recorded per story, never hidden
            refused[sid] = str(e)
            print(json.dumps(dict(story=sid, refused=str(e))), flush=True)
            continue
        rows.append(dict(story=sid, prompt=stories[sid][:OPENING], true=stories[sid][OPENING:], gen=gen))
        rec += r
        unknown += u
    with Path(str(out) + ".jsonl").open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    R = np.array(rec, float)
    np.savez(str(out) + ".npz", rec=R, stories=np.array(ids), cols=np.array(COLS))
    meta = dict(engine=qlm.ENGINE_REVISION,
                engine_so_sha256=hashlib.sha256(Path(package, "qlm/_engine.abi3.so").read_bytes()).hexdigest(),
                checkpoint_id=json.loads(Path(ckpt, "manifest.json").read_text())["checkpoint_id"],
                session="composed session" if composed else "base story_session",
                openings=str(openings_path),
                openings_sha256=text_sha256, story_ids_sha256=story_ids_sha256,
                first=first, n=len(ids), words=len(R),
                bits=float(-R[:, 3].mean() / np.log(2)),
                opening_words_outside_vocabulary=unknown, refused=refused,
                spelling_token=len(vocab) + 1 if composed else None,
                stories_with_spelling=sorted({int(s) for s in R[R[:, 2] == len(vocab) + 1, 0]}) if composed else [],
                decoding=dict(opening=OPENING, sentences=SENTENCES, temperature=TEMPERATURE, top=TOP,
                              rng="default_rng([story, 0, 61])", max_words=MAX_WORDS, max_letters=MAX_LETTERS))
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("ckpt", type=Path)
    p.add_argument("openings", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("n", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--text-sha256", required=True)
    p.add_argument("--story-ids-sha256", required=True)
    a = p.parse_args()
    run(a.package, a.ckpt, a.openings, a.first, a.n, a.out, a.text_sha256, a.story_ids_sha256)
