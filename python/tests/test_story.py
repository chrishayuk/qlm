"""Story execution through the Python bindings, on a real sentence block with a synthetic story
memory (random sparse tables; the coefficients of the FR fit's magnitude):
- qlm.story_section writes the section; a checkpoint with it (and story/1 required) loads, and
  BlockModel.story() reports it; without the requirement, or with a malformed section, loading fails;
- BlockModel.score_stories (full path, parallel) equals a StorySession's pushes bit for bit;
- every corrected distribution equals a numpy transcription of q-lm v6/refit_h1k4.py's `bits`
  (trigger, cache, in-sentence term, softmax, signed class-preserving reallocation) applied to
  the session's own base logits, to 1e-12;
- the sentence model is unchanged by the section; StorySession.sample is inverse-CDF sampling;
- limits and refusals.
The real FR story tables and their recorded result are checked in q-lm (tools/story_parity.py).

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_story.py [--ckpt DIR] [--stories 6]
"""
import argparse, os, shutil, sys, tempfile

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
sys.path.insert(0, os.path.join(R, "v6"))
import ckpt  # noqa: E402  (v6/ckpt.py: the research repo's checkpoint writer)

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
man, arrays, vocab = ckpt.load(args.ckpt)
V = len(vocab)
V1, END = V + 1, V


def table(signed):
    rows = [rng.choice(V1, size=int(rng.integers(0, 6)), replace=False) for _ in range(V1)]
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    indices = np.concatenate(rows).astype(np.int64)
    data = rng.standard_normal(len(indices)) if signed else np.abs(rng.standard_normal(len(indices)))
    return indptr, indices, data


stop = np.zeros(V1, bool)
stop[rng.choice(V, size=200, replace=False)] = True
stop[END] = True
classes = rng.integers(0, 64, size=V1)
trig, sgn = table(False), table(True)
P = {"cache_content": 2.721, "cache_stop": 0.431, "trigger": 1.48, "signed": 2.012, "in_sentence": 0.529}
sec, st_arrays = qlm.story_section(P, list(map(bool, stop)), list(map(int, classes)), 64, trig, sgn, "synthetic test tables")
check(sec["version"] == 1 and sec["classes"] == 64 and set(sec["params"]) == set(P), "story_section: the section")
check(all(np.array_equal(st_arrays["story_trigger_indptr"], trig[0]) for _ in [0]) and np.array_equal(st_arrays["story_signed_data"], sgn[2]), "story_section: the CSR arrays as given")

tmp = tempfile.mkdtemp(prefix="qlm-story-test-")


def write(name, cfg_edit=None, arr_edit=None):
    cfg = dict(man["config"])
    cfg["story"] = sec
    cfg["requires"] = ["story/1"]
    a = dict(arrays)
    a.update(st_arrays)
    if cfg_edit:
        cfg_edit(cfg)
    if arr_edit:
        arr_edit(a)
    out = os.path.join(tmp, name)
    ckpt.save(out, a, vocab, cfg, man["data"], {"producer": "qlm python/tests/test_story.py", "derived_from": man["checkpoint_id"]})
    return out


try:
    m = qlm.BlockModel(write("story"))
    base = qlm.BlockModel(args.ckpt)
    info = m.story()
    check(info is not None and info["status"] == "synthetic test tables" and info["classes"] == 64
          and all(abs(info["params"][k] - v) == 0 for k, v in P.items()), "BlockModel.story(): params, status, classes")
    check(base.story() is None, "a sentence-level checkpoint has no story memory")

    def no_req(c):
        c["requires"] = []
    raises(lambda: qlm.BlockModel(write("noreq", cfg_edit=no_req)), "a story section without story/1 is refused")

    def bad_class(a):
        x = np.array(a["story_classes"])
        x[0] = 64
        a["story_classes"] = x
    raises(lambda: qlm.BlockModel(write("badclass", arr_edit=bad_class)), "a class id out of range is refused")
    raises(lambda: qlm.story_section(P, [True] * V1, [0] * V1, 64, (trig[0][:-1],) + trig[1:], sgn, "x"), "story_section refuses a malformed table")
    raises(lambda: qlm.story_section(dict(P, extra=1.0), [True] * V1, [0] * V1, 64, trig, sgn, "x"), "story_section refuses unknown coefficients")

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
    full = m.score_stories(stories, 10_000)
    sent_lp = [np.concatenate([m.run(s)["logp"] for s in st]) for st in stories]
    worst, worst_from, exact, base_same = 0.0, 0.0, True, True
    for st, f, slp in zip(stories, full, sent_lp):
        ses = m.story_session(10_000)
        hist, hsent = {}, {}
        for k, s in enumerate(st):
            trigw = [w for w in hist if not stop[w]]
            gt = np.zeros(V1)
            for w in trigw:
                gt[trig[1][trig[0][w]:trig[0][w + 1]]] += trig[2][trig[0][w]:trig[0][w + 1]]
            gt = gt / len(trigw) if trigw else gt
            sl = [w for w in hist if stop[w] and w != END and hsent.get(w) == k - 1]
            gs = None
            if sl:
                gs = np.zeros(V1)
                for w in sl:
                    gs[sgn[1][sgn[0][w]:sgn[0][w + 1]]] += sgn[2][sgn[0][w]:sgn[0][w + 1]]
                gs /= len(sl)
            mcount = {}
            for t, y in enumerate(s):
                z0 = ses.base_logits()
                base_same &= abs((z0[y] - np.logaddexp.reduce(z0)) - slp[sum(len(x) for x in st[:k]) + t]) < 1e-12
                def corrected(z0):
                    z = z0 + P["trigger"] * gt
                    for w, n in hist.items():
                        z[w] += (P["cache_stop"] if stop[w] else P["cache_content"]) * np.log1p(n)
                    for w, n in mcount.items():
                        z[w] -= P["in_sentence"] * np.log1p(n)
                    p = np.exp(z - z.max())
                    p /= p.sum()
                    if gs is not None:
                        q = p * np.exp(P["signed"] * gs)
                        cm, qm = np.bincount(classes, p, minlength=64), np.bincount(classes, q, minlength=64)
                        p = q * (cm / qm)[classes]
                    return p

                p = corrected(z0)
                zc = z0 + 2.0 * rng.standard_normal(V1)  # caller-supplied logits (a research sentence model)
                worst_from = max(worst_from, float(np.max(np.abs(np.exp(ses.log_probs_from(zc)) - corrected(zc)))))
                lp = ses.next_log_probs()
                worst = max(worst, float(np.max(np.abs(np.exp(lp) - p))))
                worst = max(worst, abs(lp[y] - np.log(p[y])) / max(1.0, abs(np.log(p[y]))))
                exact &= ses.push(y) == f[sum(len(x) for x in st[:k]) + t]
                if y != END:
                    mcount[y] = mcount.get(y, 0) + 1
            for w in s:
                if w != END:
                    hist[w] = hist.get(w, 0) + 1
                    hsent[w] = k
        exact &= ses.sentences == len(st) and ses.tokens == sum(map(len, st))
    check(worst <= 1e-12, f"corrected distributions = the reference transcription on the session's base logits (worst {worst:.1e})")
    check(worst_from <= 1e-12, f"log_probs_from(caller logits) = the reference transcription on those logits (worst {worst_from:.1e})")
    check(exact, "score_stories (full path) = StorySession pushes (identical)")
    check(base_same, "the base logits are the sentence model's (run) at every position")
    nm = sum(len(s) for st in stories for s in st)
    bits_story = -sum(f.sum() for f in full) / nm / np.log(2)
    bits_sent = -sum(s.sum() for s in sent_lp) / nm / np.log(2)
    print(f"  (random tables, so no improvement is expected: {bits_story:.4f} bits per token with story memory, {bits_sent:.4f} without)")
    check(np.array_equal(np.concatenate([base.run(s)["logp"] for s in stories[0]]), sent_lp[0]), "the sentence model is unchanged by the story section")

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
    raises(lambda: m.story_session(10).log_probs_from(np.zeros(V1 - 1)), "log_probs_from refuses logits over another vocabulary")
    raises(lambda: m.story_session(10).log_probs_from(np.r_[np.zeros(V1 - 1), np.nan]), "log_probs_from refuses a NaN logit")
    raises(lambda: m.story_session(10).log_probs_from(np.r_[np.zeros(V1 - 1), -np.inf]), "log_probs_from refuses an infinite logit")
    raises(lambda: m.score_stories([[[V1]]], 10), "score_stories refuses a token out of range")
    raises(lambda: m.score_stories([stories[0]], 5), "score_stories refuses a story past max_tokens")
    small.reset()
    check(small.tokens == 0 and small.sentences == 0 and small.history() == [], "StorySession.reset begins a new story")

    # readout terms over named rows, on the graph: each term's row on the position's node, inspection, interventions
    tabs = {"ew": np.ascontiguousarray(0.5 * rng.standard_normal((V1, 3)))}
    terms = [{"parts": [("ew", 1), ("ew", 2)], "w": np.ascontiguousarray(0.3 * rng.standard_normal((6, V1)))},
             {"parts": [{"decayed_mean": "ew", "min_offset": 2, "decays": [0.7, 0.9]}],
              "w": np.ascontiguousarray(0.3 * rng.standard_normal((7, V1)))}]
    mr = m.with_readout_rows({"before": END, "tables": tabs, "terms": terms})
    a, plain = mr.story_session(10_000), m.story_session(10_000)
    check(plain.readout_rows() is None and plain.readout_terms() == [], "without readout terms: no rows, no terms")
    raises(lambda: m.story_session(10).set_readout_rows([]), "set_readout_rows refuses a model without readout terms")

    def summed(t):
        z = plain.base_logits()
        for x in t:
            z = z + x["contribution"]
        return z
    sums_ok = iv_ok = restore_ok = True
    for y in stories[0][0] + stories[0][1]:
        rows, t = a.readout_rows(), a.readout_terms()
        before = a.base_logits()
        sums_ok &= ([len(r) for r in rows] == [6, 7] and all(np.array_equal(r, x["row"]) for r, x in zip(rows, t))
                    and np.array_equal(summed(t), before))
        new = [rows[0], 2.0 * rows[1] + 0.25]
        a.set_readout_rows(new)
        after = a.base_logits()
        iv_ok &= (np.array_equal(a.readout_rows()[1], new[1]) and np.array_equal(summed(a.readout_terms()), after)
                  and not np.array_equal(after, before))
        a.set_readout_rows(rows)
        restore_ok &= np.array_equal(a.base_logits(), before)
        a.push(y)
        plain.push(y)
    check(sums_ok, "readout_terms: each term's row is the row on the node; the contributions add up to base_logits (identical)")
    check(iv_ok, "set_readout_rows: the readout multiplies the replaced rows (identical to the plain logits plus their contributions)")
    check(restore_ok, "set_readout_rows: restoring the computed rows restores base_logits (identical)")
    rows = a.readout_rows()
    raises(lambda: a.set_readout_rows(rows[:1]), "set_readout_rows refuses a count that is not the terms'")
    raises(lambda: a.set_readout_rows([rows[0], rows[1][:-1]]), "set_readout_rows refuses a width that is not the term's")
    raises(lambda: a.set_readout_rows([rows[0], np.r_[rows[1][:-1], np.nan]]), "set_readout_rows refuses a value that is not finite")
    check(all(np.array_equal(x, y) for x, y in zip(a.readout_rows(), rows)), "a refused intervention changes nothing")

    # replaced coefficients (calibration): none replaced is the same model; all zero is the sentence model
    same = m.with_story_params().score_stories(stories, 10_000)
    check(all(np.array_equal(a, b) for a, b in zip(same, full)), "with_story_params() keeps the scores (identical)")
    zero = m.with_story_params(cache_content=0.0, cache_stop=0.0, trigger=0.0, signed=0.0, in_sentence=0.0)
    zs = zero.score_stories(stories, 10_000)
    dz = max(float(np.abs(a - b).max()) for a, b in zip(zs, sent_lp))
    check(dz < 1e-12, f"every coefficient zero: the sentence model's own log-probabilities (max diff {dz:.1e})")
    half = m.with_story_params(cache_content=P["cache_content"] / 2)
    hp = half.story()["params"]
    check(hp["cache_content"] == P["cache_content"] / 2 and hp["trigger"] == m.story()["params"]["trigger"]
          and "replaced" in half.story()["status"] and m.story()["params"]["cache_content"] == P["cache_content"],
          "with_story_params replaces only the named coefficient, and leaves the original model unchanged")
    check(not all(np.array_equal(a, b) for a, b in zip(half.score_stories(stories, 10_000), full)), "a replaced coefficient changes the scores")
    raises(lambda: m.with_story_params(cache=1.0), "with_story_params refuses an unknown coefficient")
    raises(lambda: m.with_story_params(trigger=float("nan")), "with_story_params refuses a non-finite coefficient")
    raises(lambda: base.with_story_params(trigger=1.0), "with_story_params refuses a model without story memory")
    # the sentence-opening operator's weight: 0 removes it (this model has none, so nothing changes); a weight for an
    # operator the checkpoint does not have is refused
    nop = m.with_story_params(opening=0.0).score_stories(stories, 10_000)
    check(all(np.array_equal(a, b) for a, b in zip(nop, full)), "with_story_params(opening=0) on a model without the operator keeps the scores")
    raises(lambda: m.with_story_params(opening=1.0), "with_story_params refuses an opening weight without an opening operator")
finally:
    for root, _, files in os.walk(tmp):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o644)
    shutil.rmtree(tmp, ignore_errors=True)

print("STORY OK" if not fails else f"STORY FAIL: {fails}")
sys.exit(1 if fails else 0)
