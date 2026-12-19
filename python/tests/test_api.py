"""The `qlm` package (qlm.load, qlm.Model): the forward pass written out step by step equals the engine's own
account (`explain`) for BC and FR; the pinned numbers the attention video shows; interventions; text handling;
the research API's re-exports. Every number is the engine's (the package only composes its steps).

    QLM_RESEARCH=../esoteric/q-lm python python/tests/test_api.py
    QLM_BC=bc QLM_FR=fr QLM_HOME=$(mktemp -d) python python/tests/test_api.py     # the published checkpoints
"""
import os, sys

import numpy as np
import qlm

R = os.path.abspath(os.environ.get("QLM_RESEARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm"))
# QLM_BC=bc QLM_FR=fr: the published checkpoints (downloaded and verified into $QLM_HOME), e.g. from a clean wheel install
BC = os.environ.get("QLM_BC") or os.path.join(R, "ckpt", "fblock-F1-100k-att-learnBC")
FR = os.environ.get("QLM_FR") or os.path.join(R, "ckpt", "ctx100k-ro30000-H1@3+K4@3-coopFR")
PARK = "the dog wanted to play with the cat , so the dog ran to the"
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
    """The forward pass as the video writes it (BC: no role blocks; FR: its role blocks given)."""
    ctx = model.context(text)
    q, K = model.query(ctx.current), model.keys(ctx.words)
    content = model.content_scores(q, K)
    distance = model.distance_scores(ctx.distances)
    by_query = model.query_distance_scores(q, ctx.distances)
    scores = content + distance + by_query
    weights = model.attention_rule(scores)
    read = model.read(ctx.words, weights)
    roles = model.role_columns(text) if model.engine.roles() else None
    logits = model.readout(model.state(ctx.current, read, roles=roles))
    return ctx, content, distance, by_query, scores, weights, read, logits


def main():
    # research API compatibility: the engine's names are re-exported by the package
    for n in ("BlockModel", "AttentionStep", "Session", "StorySession", "linear_logits", "checkpoint_manifest", "Hmm"):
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

    for path, name in ((BC, "bc"), (FR, "fr")):
        m = qlm.load(path)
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
        check(all(abs(p["current"] + p["read"] + p["bias"] + sum(p["roles"]) - p["logit"]) < 1e-11 for p in parts),
              f"{name}: logit parts sum to the logit")

    bc = qlm.load(BC)
    p = dict(bc.predict(PARK, top=3))
    check(round(p["park"] * 100, 2) == 9.88, "bc: park 9.88%")
    check(round(dict(bc.predict(PARK, top=10000, read=False)).get("park", 0) * 100, 2) == 0.07, "bc: park 0.07% without the read")
    a = bc.attention(PARK)
    top3 = bc.top(a.weights, a.words, 3)
    check([w for w, _ in top3] == ["ran", "to", "dog"] and [round(x * 100, 1) for _, x in top3] == [33.4, 31.0, 20.3],
          "bc: weights ran 33.4%, to 31.0%, dog 20.3%")
    near = bc.nearest(a.read, 2)
    check([w for w, _ in near] == ["ran", "hopped"] and [round(c, 2) for _, c in near] == [0.61, 0.59], "bc: read nearest ran 0.61, hopped 0.59")

    check(repr(bc.predict(PARK, top=3)) == "park 9.88%  boat 2.57%  store 2.50%", "repr of a prediction")
    check(repr(near) == "ran 0.61  hopped 0.59" and isinstance(near, list) and near[0][0] == "ran", "repr of nearest; still a list")
    check(repr(a.row("dog")).startswith("{'word': 'dog', 'position': 12, 'distance': 3, 'content': -0.342"), "repr of a row")
    check(a.row("dog")["weight"] == float(a.weights[11]), "a row keeps full precision")
    check(repr(a).splitlines()[0] == "attention at 'the': 14 earlier words, entropy 2.36 bits", "repr of the table")

    fr = qlm.load(FR)
    check(round(dict(fr.predict(PARK, top=3))["park"] * 100, 2) == 11.01, "fr: park 11.01%")
    check(round(dict(fr.predict(PARK, top=10000, read=False)).get("park", 0) * 100, 2) == 0.24, "fr: park 0.24% without the read")
    check(round(dict(fr.predict(PARK, top=3, attend=14))["park"] * 100, 2) == 50.61, "fr: attend 14 ('to'): park 50.61%")
    d12 = dict(fr.predict(PARK, top=10, attend=12))
    check(round(d12["cat"] * 100, 2) == 21.59 and round(d12["dog"] * 100, 2) == 8.68, "fr: attend 12 ('dog'): cat 21.59%, dog 8.68%")
    check(fr.predict(PARK, top=10, attend="dog") == fr.predict(PARK, top=10, attend=12), "fr: attend a word = its last occurrence")
    check(fr.predict(PARK, top=10, attend=2) == fr.predict(PARK, top=10, attend=12),
          "fr: both occurrences of 'dog' give the same prediction (values are per word)")
    raises(lambda: fr.predict(PARK, attend=15), "attending the current word is refused")
    raises(lambda: fr.predict(PARK, attend="park"), "attending a word not in the context is refused")
    raises(lambda: fr.state("the", np.zeros(64)), "fr: state() needs the role blocks given")
    import tempfile
    os.environ["QLM_HOME"] = tempfile.mkdtemp()
    raises(lambda: qlm.load("fr", offline=True), "offline load of an uncached published model is refused")

    print(f"{len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
