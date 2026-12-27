"""The `qlm` package (qlm.load, qlm.Model): the forward pass written out step by step equals the engine's own
account (`explain`); predictions, the attention table, the nearest words and their printed forms follow from the
engine's numbers; interventions (the read removed, attention forced onto one word); text handling; the research API's
re-exports. Every number is the engine's (the package only composes its steps). Self-contained: on the small native
model the test writes (native_fixture.written).

With --published, also the numbers the attention video shows, pinned on the published checkpoint bc (a historical
format 2 model, downloaded and verified into $QLM_HOME), and the refusal of an offline load of an uncached published
model (make test-py-registry).

    python python/tests/test_api.py
    QLM_HOME=$(mktemp -d) python python/tests/test_api.py --published
"""
import os, sys, tempfile

import numpy as np
import qlm
from native_fixture import written

PARK = "the dog wanted to play with the cat , so the dog ran to the"
# the native model's vocabulary: PARK's words, and words PARK does not hold
WORDS = ["the", "dog", "wanted", "to", "play", "with", "cat", ",", "so", "ran", "park", "boat", "."]
FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def close(a, b, tol=1e-12):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) <= tol


def raises(f, what):
    try:
        f()
    except (ValueError, FileNotFoundError):
        check(True, what)
        return
    check(False, what)


def written_out(model, text):
    """The forward pass as the video writes it."""
    ctx = model.context(text)
    q, K = model.query(ctx.current), model.keys(ctx.words)
    content = model.content_scores(q, K)
    distance = model.distance_scores(ctx.distances)
    by_query = model.query_distance_scores(q, ctx.distances)
    scores = content + distance + by_query
    weights = model.attention_rule(scores)
    read = model.read(ctx.words, weights)
    logits = model.readout(model.state(ctx.current, read))
    return ctx, content, distance, by_query, scores, weights, read, logits


def native(m):
    """On the native model: the written-out forward pass, predictions, the table, the nearest words, interventions."""
    name = "native"
    e = qlm._engine.explain(m.engine, m.ids(PARK))
    ctx, content, distance, by_query, scores, weights, read, logits = written_out(m, PARK)
    check(ctx.words == m.words(PARK)[:-1] and ctx.current == "the", f"{name}: context words and current word")
    check([m.word(t) for t in e["tokens"]] == ctx.words, f"{name}: candidates are the earlier words in order")
    check(list(e["distances"]) == ctx.distances, f"{name}: distances")
    check(close(content, e["content"]), f"{name}: content scores = explain")
    check(close(distance, e["distance"]), f"{name}: distance scores = explain")
    check(close(by_query, e["by_query"]), f"{name}: query-distance scores = explain")
    check(close(scores, e["scores"], 1e-12), f"{name}: summed score = the engine's score")
    check(close(weights, e["weights"]), f"{name}: weights = explain")
    check(close(read, e["read"]), f"{name}: read = explain")
    check(close(logits, e["logits"], 1e-11), f"{name}: logits of the written-out state = explain")
    check(close(qlm.softmax(logits), qlm.softmax(e["logits"]), 1e-12), f"{name}: softmax")
    a = m.attention(PARK)
    check(close(a.weights, e["weights"]) and a.row(3)["word"] == "wanted", f"{name}: attention table and row by position")
    parts = m.logit_parts(PARK, ["park", "cat"])
    check(all(abs(p["current"] + p["read"] + p["bias"] - p["logit"]) < 1e-11 for p in parts),
          f"{name}: logit parts sum to the logit")

    p = qlm.softmax(e["logits"])
    best = sorted(range(len(p)), key=lambda i: (-p[i], i))[:3]
    want = [(m.word(i), float(p[i])) for i in best]
    got = m.predict(PARK, top=3)
    check([w for w, _ in got] == [w for w, _ in want] and close([x for _, x in got], [x for _, x in want]),
          "predict: the top words of the engine's distribution, most probable first")
    check(repr(got) == "  ".join(f"{w} {x * 100:.2f}%" for w, x in got), "repr of a prediction")
    bare = qlm.softmax(e["logits_without_read"])
    unread = dict(m.predict(PARK, top=10000, read=False))
    check(all(abs(unread[m.word(i)] - bare[i]) < 1e-12 for i in range(len(bare)) if m.word(i) in unread)
          and unread != dict(m.predict(PARK, top=10000)), "read=False: the distribution with the read removed")
    a = m.attention(PARK)
    top3 = m.top(a.weights, a.words, 3)
    order = sorted(range(len(a.weights)), key=lambda i: -a.weights[i])[:3]
    check([x for _, x in top3] == [float(a.weights[i]) for i in order], "the attention table's top weights")
    near = m.nearest(a.read, 2)
    check(isinstance(near, list) and len(near) == 2 and near[0][1] >= near[1][1], "nearest: a list, most similar first")
    check(repr(near) == "  ".join(f"{w} {c:.2f}" for w, c in near), "repr of nearest")
    check(repr(a.row("dog")).startswith("{'word': 'dog', 'position': 12, 'distance': 3, 'content': "), "repr of a row")
    check(a.row("dog")["weight"] == float(a.weights[11]), "a row keeps full precision")
    w = np.asarray(a.weights, float)
    w = w[w > 0] / w.sum()  # the entropy of the weights normalised over the words read
    bits = float(-np.sum(w * np.log2(w)))
    check(repr(a).splitlines()[0] == f"attention at 'the': 14 earlier words, entropy {bits:.2f} bits", "repr of the table")

    # interventions: attention forced onto one earlier word, everything else unchanged
    values = np.asarray(m.engine.value_table())
    to = m.attention(PARK, attend=14)
    check(list(to.weights) == [1.0 if i == 13 else 0.0 for i in range(14)] and close(to.read, values[m.index["to"]]),
          "attend 14 ('to'): all the weight on it, and the read is its value row")
    check(m.predict(PARK, top=5, attend=14) != m.predict(PARK, top=5), "attending one word changes the prediction")
    check(m.predict(PARK, top=10, attend="dog") == m.predict(PARK, top=10, attend=12), "attend a word = its last occurrence")
    check(m.predict(PARK, top=10, attend=2) == m.predict(PARK, top=10, attend=12),
          "both occurrences of 'dog' give the same prediction (values are per word)")
    raises(lambda: m.predict(PARK, attend=15), "attending the current word is refused")
    raises(lambda: m.predict(PARK, attend="park"), "attending a word not in the context is refused")


def published():
    """The numbers the attention video shows, pinned on bc; an offline load of an uncached published model."""
    bc = qlm.load("bc")
    p = dict(bc.predict(PARK, top=3))
    check(round(p["park"] * 100, 2) == 9.88, "bc: park 9.88%")
    check(round(dict(bc.predict(PARK, top=10000, read=False)).get("park", 0) * 100, 2) == 0.07, "bc: park 0.07% without the read")
    a = bc.attention(PARK)
    top3 = bc.top(a.weights, a.words, 3)
    check([w for w, _ in top3] == ["ran", "to", "dog"] and [round(x * 100, 1) for _, x in top3] == [33.4, 31.0, 20.3],
          "bc: weights ran 33.4%, to 31.0%, dog 20.3%")
    near = bc.nearest(a.read, 2)
    check([w for w, _ in near] == ["ran", "hopped"] and [round(c, 2) for _, c in near] == [0.61, 0.59], "bc: read nearest ran 0.61, hopped 0.59")

    check(repr(bc.predict(PARK, top=3)) == "park 9.88%  boat 2.57%  store 2.50%", "bc: repr of a prediction")
    check(repr(near) == "ran 0.61  hopped 0.59" and isinstance(near, list) and near[0][0] == "ran", "bc: repr of nearest; still a list")
    check(repr(a.row("dog")).startswith("{'word': 'dog', 'position': 12, 'distance': 3, 'content': -0.342"), "bc: repr of a row")
    check(a.row("dog")["weight"] == float(a.weights[11]), "bc: a row keeps full precision")
    check(repr(a).splitlines()[0] == "attention at 'the': 14 earlier words, entropy 2.36 bits", "bc: repr of the table")
    os.environ["QLM_HOME"] = tempfile.mkdtemp()
    raises(lambda: qlm.load("bc", offline=True), "offline load of an uncached published model is refused")


def main():
    # research API compatibility: the engine's names are re-exported by the package
    for n in ("BlockModel", "Session", "StorySession", "linear_logits", "checkpoint_manifest"):
        check(hasattr(qlm, n), f"qlm.{n} is still exported")
    check(qlm.__version__ == qlm._engine.__version__, "version from the engine")
    check(qlm.tokenize("Lily's dog ran!") == ["lily", "'", "s", "dog", "ran", "!"], "tokenize (the CLI's tokenizer)")
    for bad, what in (([-np.inf, -np.inf], "no mass"), ([0.0, np.nan], "NaN"), ([0.0, np.inf], "+inf")):
        try:
            qlm.softmax(np.array(bad))
            check(False, f"softmax refuses {what}")
        except ValueError:
            check(True, f"softmax refuses {what} (never a uniform or NaN row)")
    try:  # the Python step takes finite scores only: a mask is refused at the boundary, not normalised
        qlm.softmax(np.array([-np.inf, 1.5]))
        check(False, "softmax refuses a masked score")
    except ValueError:
        check(True, "softmax refuses a masked score (finite scores only)")

    with tempfile.TemporaryDirectory() as folder:
        native(qlm.load(written(folder, words=WORDS)))
    if sys.argv[1:] == ["--published"]:
        published()

    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
