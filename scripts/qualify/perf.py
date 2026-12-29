"""Qualification workload: timing and determinism of greedy prediction on fixed text (one process, one engine build).

Runs against whichever ``qlm`` package is first on the path (the harness puts a build's package dir on PYTHONPATH and
checks ``qlm.__file__``). Prints one ``QUALIFY_JSON {...}`` line: per workload the throughput and the sha256 of every
output (greedy ids and the float64 bytes of every distribution), each workload run twice in this process.

    python scripts/qualify/perf.py --ckpt BASE_CKPT [--composed NR7_CKPT --research DIR] [--tokens 200]

Workloads (all deterministic, no sampling):
- ``load``: open and verify the base checkpoint (seconds);
- ``score``: every token's log-probability through a story session (``engine.story_session`` pushes) on a fixed
  story repeated ``--score-stories`` times; tokens per second, and bits per token;
- ``story_greedy``: the base checkpoint's story session, a fixed prompt pushed unscored, then ``--tokens`` greedy
  steps (argmax of ``next_log_probs``, lowest id on ties); tokens per second;
- ``composed_greedy``: the composed checkpoint's whole composition (``model.session()``, its numeric read policy
  registered from ``--research``), the same prompt, ``--tokens`` greedy steps; tokens per second.
"""
import argparse, hashlib, json, os, sys, time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--composed", default=None)
ap.add_argument("--research", default=None, help="the python/research dir holding numop_policy.py")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--score-stories", type=int, default=64)
args = ap.parse_args()

import qlm  # noqa: E402

PROMPT = ("Once upon a time there was a little girl named Lily. She liked to play in the park with her dog. "
          "One day she saw a big red ball under a tree. Lily ran to the")
SCORE_TEXT = (PROMPT + " ball. The dog barked and wagged its tail. Lily laughed and threw the ball. "
              "The dog ran after it and brought it back. They played all day and were very happy.")


def argmax(lp):
    return int(np.argmax(lp))  # first maximum: lowest id on ties


def greedy(session, n, end=None):
    """n greedy steps; returns (ids, sha256 of every distribution's float64 bytes, seconds)."""
    h, ids = hashlib.sha256(), []
    t0 = time.perf_counter()
    for _ in range(n):
        lp = np.ascontiguousarray(session.next_log_probs(), dtype=np.float64)
        h.update(lp.tobytes())
        t = argmax(lp)
        session.push(t)
        ids.append(t)
    return ids, h.hexdigest(), time.perf_counter() - t0


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


out = {"qlm_file": os.path.abspath(qlm.__file__), "engine_revision": getattr(qlm, "ENGINE_REVISION", None),
       "tokens": args.tokens}

t0 = time.perf_counter(); m = qlm.load(args.ckpt); out["load_seconds"] = time.perf_counter() - t0
out["checkpoint_id"] = m.id

# score: every token's log-probability over fixed stories, pushed through a story session
def sentences(ids, end):
    out, cur = [], []
    for t in ids:
        cur.append(int(t))
        if t == end:
            out.append(cur); cur = []
    return out + ([cur + [end]] if cur else [])


story = sentences(m.encode(SCORE_TEXT), m.END)
stories = [story] * args.score_stories
n_tok = sum(len(x) for x in story) * len(stories)
runs = []
for _ in range(2):
    t0 = time.perf_counter()
    lps = []
    for st in stories:
        s = m.engine.story_session(4096)
        lps.append(np.array([s.push(t) for t in sum(st, [])], dtype=np.float64))
    dt = time.perf_counter() - t0
    h = hashlib.sha256()
    for a in lps:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    runs.append({"sha": h.hexdigest(), "tokens_per_second": n_tok / dt, "total_logp": float(sum(a.sum() for a in lps))})
out["score"] = {"tokens_per_second": max(r["tokens_per_second"] for r in runs), "tokens": n_tok, "sha": runs[0]["sha"],
                "bits_per_token": -runs[0]["total_logp"] / n_tok / np.log(2),
                "in_process_identical": runs[0]["sha"] == runs[1]["sha"]}

# story greedy: the base checkpoint's story session
prompt_ids = m.encode(PROMPT)
runs = []
for _ in range(2):
    s = m.engine.story_session(len(prompt_ids) + args.tokens + 8)
    for t in prompt_ids:
        s.push_unscored(int(t))
    ids, dsha, dt = greedy(s, args.tokens)
    runs.append({"ids_sha": ids_sha(ids), "dist_sha": dsha, "tokens_per_second": args.tokens / dt,
                 "text": m.decode(ids)[:200]})
out["story_greedy"] = {"tokens_per_second": max(r["tokens_per_second"] for r in runs),
                       "ids_sha": runs[0]["ids_sha"], "dist_sha": runs[0]["dist_sha"], "text": runs[0]["text"],
                       "in_process_identical": all(r["ids_sha"] == runs[0]["ids_sha"] and r["dist_sha"] == runs[0]["dist_sha"]
                                                   for r in runs)}

# composed greedy: the whole composition of a composed checkpoint
if args.composed:
    if args.research:
        sys.path.insert(0, args.research)
    import numop_policy as NP  # noqa: E402
    NP.register()
    t0 = time.perf_counter(); c = qlm.load(args.composed); _ = c.composition
    out["composed_load_seconds"] = time.perf_counter() - t0
    out["composed_checkpoint_id"] = c.id
    runs = []
    for _ in range(2):
        s = c.session(4096)
        s.push_text(PROMPT)
        ids, dsha, dt = greedy(s, args.tokens)
        runs.append({"ids_sha": ids_sha(ids), "dist_sha": dsha, "tokens_per_second": args.tokens / dt,
                     "text": c.decode(ids)[:200]})
    out["composed_greedy"] = {"tokens_per_second": max(r["tokens_per_second"] for r in runs),
                              "ids_sha": runs[0]["ids_sha"], "dist_sha": runs[0]["dist_sha"], "text": runs[0]["text"],
                              "in_process_identical": all(r["ids_sha"] == runs[0]["ids_sha"]
                                                          and r["dist_sha"] == runs[0]["dist_sha"] for r in runs)}

print("QUALIFY_JSON " + json.dumps(out), flush=True)
