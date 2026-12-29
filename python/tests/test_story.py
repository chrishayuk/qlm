"""Story execution through the Python bindings, on a real sentence block:
- a StorySession's base logits and pushes are the sentence model's (run) at every position, sentence by sentence;
- StorySession.sample is inverse-CDF sampling;
- limits and refusals.

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_story.py [--ckpt DIR] [--stories 6]
"""
import argparse, os, sys

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(R, "v6"))
import ckpt  # noqa: E402  (v6/ckpt.py: the research repo's checkpoint reader)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(R, "ckpt", "ctx100k-ro30000-H1@3+K4@3-coopFR"))
ap.add_argument("--stories", type=int, default=6)
args = ap.parse_args()
fails = []

def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def raises(f, what):
    try:
        f()
    except ValueError:
        check(True, what)
        return
    check(False, what + " (no ValueError)")


rng = np.random.default_rng(1)
m = qlm.block.BlockModel(args.ckpt)
_, _, vocab = ckpt.load(args.ckpt)
V = len(vocab)
V1, END = V + 1, V

# stories from the development split: consecutive sentences, all in the vocabulary
wid = {w: i for i, w in enumerate(vocab)}
lines = [l.split() for l in open(os.path.join(R, "data", "ts", "dev.txt")).readlines()[2000:2600]]
stories, cur = [], []
for ws in lines:
    if ws and all(w in wid for w in ws):
        cur.append([wid[w] for w in ws] + [END])
    if len(cur) == 8:
        stories.append(cur)
        cur = []
    if len(stories) == args.stories:
        break
sent_lp = [np.concatenate([m.run(s)["logp"] for s in st]) for st in stories]
exact, base_same = True, True
for st, slp in zip(stories, sent_lp):
    ses = m.story_session(10_000)
    for k, s in enumerate(st):
        for t, y in enumerate(s):
            z0 = ses.base_logits()
            at = sum(len(x) for x in st[:k]) + t
            base_same &= abs((z0[y] - np.logaddexp.reduce(z0)) - slp[at]) < 1e-12
            exact &= abs(ses.push(y) - slp[at]) < 1e-12
    exact &= ses.sentences == len(st) and ses.tokens == sum(map(len, st))
check(base_same, "the base logits are the sentence model's (run) at every position")
check(exact, "StorySession pushes = the sentence model's log-probabilities, sentence by sentence")

# sampling, limits, refusals
ses = m.story_session(10_000)
for t in stories[0][0]:
    ses.push_unscored(t)
ok = True
for u in rng.random(30):
    lp = ses.next_log_probs()
    want = min(int(np.searchsorted(np.cumsum(np.exp(lp)), u, side="right")), len(lp) - 1)
    got = ses.sample(float(u))
    ok &= got == want
    ses.push(got)
check(ok, "StorySession.sample(u) = inverse-CDF sampling of next_log_probs")
check(ses.total_logp is None and ses.history()[0] is None, "a prompt appended unscored leaves total_logp None")
small = m.story_session(3)
for t in stories[0][0][:3]:
    small.push(t)
raises(lambda: small.push(stories[0][0][3]), "StorySession refuses tokens past max_tokens")
raises(lambda: m.story_session(10).push(V1), "StorySession refuses a token out of range")
raises(lambda: m.story_session(10).sample(1.0), "StorySession.sample refuses u = 1")
small.reset()
check(small.tokens == 0 and small.sentences == 0 and small.history() == [], "StorySession.reset begins a new story")

print("STORY OK" if not fails else f"STORY FAIL: {fails}")
sys.exit(1 if fails else 0)
