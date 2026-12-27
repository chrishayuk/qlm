"""Streamed story features and the inspected position, from Python (engine requirement 16). The checks that need no
particular model run on a small native model written here; then all of them run on the published checkpoints (bc,
fr) with a synthetic story read and interaction block added, so that every kind of read acts:
- features equal a story session's own states exactly, and each read equals what ablating it takes away;
- batches, thread counts and dtypes do not change a value; batches are bounded and stories are taken lazily;
- under an admission policy (requirement 14) one session equals the two it replaces;
- an inspected position agrees with the features, explains its weights and changes nothing; refusals.

    QLM_HOME=~/.cache/qlm QLM_OFFLINE=1 python python/tests/test_story_features.py
"""
import sys
import tempfile

import numpy as np
import qlm
from qlm.learn import Interaction, StoryRead

from test_native_write import written

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def raises(f, what):
    try:
        f()
    except ValueError:
        return check(True, what)
    check(False, what)


def flat(b):
    return {**{k: v for k, v in b.items() if k != "reads"}, **{"reads." + k: v for k, v in b["reads"].items()}}


def joined(batches):
    batches = [flat(b) for b in batches]
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def states(eng, toks):
    s, out = eng.story_session(len(toks)), []
    for t in toks:
        out.append(s.readout_input())
        s.push_unscored(t)
    return np.array(out)


def built(eng, d, rng):
    """The checkpoint's model with a story read and an interaction block; also the parts' ablations."""
    rows, width = np.asarray(eng.value_table()).shape[0], np.asarray(eng.readout()).shape[0] - 1
    din = eng.heads()["first_pass_width"]
    sr = StoryRead(rng.normal(0, .1, (rows, d)), rng.normal(0, .3, (din, 2)), rng.normal(0, .3, (d, 2)), 2)
    blk = Interaction(rng.normal(0, .1, (width, 3)), rng.normal(0, .1, (width, 3)), rng.normal(0, .1, (3, 2 * d)),
                      np.zeros(width), np.ones(width))
    full = eng.with_story_read(sr)
    zero = np.zeros((rows, d))
    without = {"primary": full.with_values(zero), "story": eng}
    if eng.heads()["context"] is not None:
        without["primary.context"] = full.with_context(None)
    for i, h in enumerate(eng.heads()["heads"]):
        without[f"head{i}"] = full.with_head(i, values=zero)
    return full.with_interaction(blk), full, without

def features(name, eng, plain, without, d, stories, full):
    """The streamed features against a story session's own states, read by read, batch by batch. `full`: the model
    has a story read and an interaction block, and their absence is a failure."""
    n = sum(map(len, stories))
    one = list(eng.story_features(iter(stories), max_rows=n, threads=1, dtype="float64"))
    check(len(one) == 1 and len(one[0]["x"]) == n, f"{name}: one batch of {n} rows")
    a = joined(one)
    check(np.array_equal(a["x"], np.concatenate([states(eng, s) for s in stories])),
          f"{name}: x equals the session's readout input exactly")
    total = a["base"] + (a["interaction"] if full else a.get("interaction", 0))
    for k, arr in one[0]["reads"].items():
        total[:, d:2 * d] += arr
    check(np.abs(total - a["x"]).max() < 1e-12, f"{name}: base + reads + interaction = x")
    check(not a["base"][:, d:2 * d].any(), f"{name}: the base has empty read columns")
    whole = np.concatenate([states(plain, s) for s in stories])
    for k, eng2 in without.items():
        gone = (whole - np.concatenate([states(eng2, s) for s in stories]))[:, d:2 * d]
        check(np.abs(gone - one[0]["reads"][k]).max() < 1e-12 and np.abs(gone).max() > 1e-6,
              f"{name}: {k} equals its ablation")
    check(a["token"].tolist() == sum(stories, []), f"{name}: the predicted tokens")
    small = list(eng.story_features(iter(stories), max_rows=max(map(len, stories)), threads=3, dtype="float64"))
    check(len(small) > 1 and all(len(b["x"]) <= max(map(len, stories)) for b in small), f"{name}: bounded batches")
    b = joined(small)
    check(all(np.array_equal(a[k], b[k]) for k in a), f"{name}: batching and threads change nothing")
    f = joined(eng.story_features(stories, max_rows=n, threads=2))
    check(f["x"].dtype == np.float32 and np.array_equal(f["x"], a["x"].astype(np.float32)), f"{name}: float32")
    s = eng.story_session(n)
    ok = True
    for r, t in enumerate(stories[0]):
        i = s.inspect()
        ok &= np.array_equal(i["x"], a["x"][r]) and np.array_equal(s.readout_input(), a["x"][r])
        ok &= all(np.array_equal(p["contribution"], a["reads." + k][r]) for k, p in i["reads"].items())
        if full:
            st, w = i["addressing"]["story"], i["reads"]["story"]["weight"]
        else:
            st, w = i["addressing"].get("story"), i["reads"].get("story", {}).get("weight", ())
        if len(w):
            e = np.exp(st["score"] - st["score"].max())
            ok &= np.allclose(e / e.sum(), w, atol=1e-12) and None not in st["node"]
        s.push(t)
    check(ok, f"{name}: the inspected position agrees with the features and changes nothing")


def admission(name, eng, enc, n):
    """One session under an admission policy against the two sessions it replaces."""
    rules = {"story_read": {"observed": "all", "statistical": 1}, "memory": {"observed": "all"}}
    one, free = eng.story_session(n, admission=rules), eng.story_session(n)
    done, ok, differs = [], True, False
    for sent, origin in [(enc[0], "observed"), (enc[1], "statistical"), (enc[2], "statistical"), (enc[0], "statistical")]:
        read, mem = eng.story_session(n), eng.story_session(n)
        given = [s for s, o in done if o == "observed"]
        for s, keep in ((read, given + [s for s, o in done if o == "statistical"][-1:]), (mem, given)):
            for t in sum(keep, []):
                s.push_unscored(t)
        for t in sent:
            lp = one.next_log_probs()
            ok &= np.array_equal(lp, mem.log_probs_from(read.base_logits()))
            differs |= not np.array_equal(lp, free.next_log_probs())
            one.push(t, origin)
            for s in (read, mem, free):
                s.push_unscored(t)
        done.append((sent, origin))
    check(ok and differs, f"{name}: an admission policy equals the two sessions it replaces")
    seen = {p for a in one.inspect()["addressing"].values() for p in a["provenance"]}
    check(seen == {"observed", "statistical"}, f"{name}: candidates carry their origin")
    raises(lambda: one.push(0), f"{name}: a policy needs every token's origin")


def streams(eng, stories, end):
    """What the stream takes, bounds and refuses: nothing here depends on which model it is."""
    def taken():
        for s in stories:
            seen.append(1)
            yield s
    seen = []
    it = eng.story_features(taken(), max_rows=max(map(len, stories)), threads=1)
    check(not seen, "nothing is read before the first batch")
    next(it)
    check(len(seen) == 2, "only the next story beyond a batch is read ahead")
    raises(lambda: next(eng.story_features([[end + 1]], max_rows=9, threads=1)), "a token out of range is refused")
    raises(lambda: next(eng.story_features([[0] * 9], max_rows=8, threads=1)), "a story past max_rows is refused")

    def broken():
        yield stories[0]
        raise KeyError("the caller's own error")
    good, big = stories[0], 4 * max(map(len, stories))
    for bad, what in (([good, stories[1], [end + 1], good], "a bad token"), ([good, [0] * (big + 1), good], "a long story"),
                      (broken(), "the caller's iterator failing")):
        it, got = eng.story_features(bad, max_rows=big, threads=1), []
        try:
            for b in it:
                got += b["story"].tolist()
            check(False, f"{what}: an error")
        except (ValueError, KeyError):
            check(sorted(set(got)) == ([0, 1] if what == "a bad token" else [0]), f"{what}: the stories before it are returned")
        check(list(it) == [], f"{what}: the stream has ended")
    many = [len(set(b["story"].tolist())) for b in eng.story_features([[], [], good, []] * 9, max_rows=big, threads=1)]
    check(sum(many) == 9, "empty stories have no rows and lose none")

    def endless():
        while True:
            seen.append(1)
            yield []
    seen = []
    next(eng.story_features(endless(), max_rows=7, threads=1))
    check(len(seen) == 7, "a batch takes a bounded number of empty stories")
    raises(lambda: eng.story_features([], max_rows=0, threads=1), "max_rows must be positive")
    raises(lambda: eng.story_features([], max_rows=1, threads=0), "threads must be positive")
    raises(lambda: eng.story_features([], max_rows=1, threads=1, dtype="int8"), "an unknown dtype is refused")
    check(list(eng.story_features([], max_rows=1, threads=1)) == [], "no stories, no batches")
    for bad in ({"reader": {}}, {"memory": {"guess": "all"}}, {"memory": {"observed": "some"}}, {"memory": {"observed": -1}}):
        raises(lambda: eng.story_session(9, admission=bad), f"refused: admission {bad}")
    raises(lambda: eng.story_session(9).push(0, "guess"), "an unknown origin is refused")


def native(folder):
    """The small native model, with three sentences over its six words: no story read, heads or interaction."""
    eng = qlm.load(written(folder)).engine
    end = np.asarray(eng.readout()).shape[1] - 1
    enc = [[0, 1, 2, 3, end], [1, 4, 0, 2, 1, end], [5, 3, end]]
    stories = [enc[0] + enc[1] + enc[2], enc[2] + [end] + enc[0][:3], enc[1] * 3]
    d = np.asarray(eng.value_table()).shape[1]
    features("native", eng, eng, {}, d, stories, full=False)
    streams(eng, stories, end)


def main():
    with tempfile.TemporaryDirectory() as folder:
        native(folder)
    for name in ("bc", "fr"):
        m = qlm.load(name, offline=True)
        d = np.asarray(m.engine.value_table()).shape[1]
        eng, plain, without = built(m.engine, d, np.random.default_rng(0))
        end = np.asarray(m.engine.readout()).shape[1] - 1  # words 0..V, then END
        sents = ["the dog wanted to play .", "the cat ran to the park .", "she was happy ."]
        enc = [[t for t in m.encode(s) if t != end] + [end] for s in sents]
        stories = [enc[0] + enc[1] + enc[2], enc[2] + [end] + enc[0][:3], enc[1] * 3]
        features(name, eng, plain, without, d, stories, full=True)
        admission(name, eng, enc, sum(map(len, stories)))
    streams(eng, stories, end)
    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
