"""Effects from Python (qlm.capabilities): every SEM-001 acquisition reproduced through the bindings, evaluation, JSON
round trip and identity. Applying an effect to the graph is tested in Rust (`crates/qlm-block/tests/effects*.rs`).
Self-contained: the fixtures are repository files.

    python -m pytest python/tests/test_effects.py
"""
import json
import os

import pytest

from qlm import capabilities as C

HERE = os.path.dirname(__file__)
APPLY = os.path.join(HERE, "../../crates/qlm-block/tests/fixtures/sem001_effects.json")
ACQUIRE = os.path.join(HERE, "../../crates/qlm-synth/tests/fixtures/sem001_effect_acquire.json")

STEPS = {"base": 16, "per_unit": 0, "max": 16}
ALU = dict(result_bits=256, work_bits=512, store_bits=1 << 16)
PLAN = dict(ops=["ADD", "SUB"], max_size=2, max_terms=1000, max_orientations=2, steps=STEPS, store_bits=1 << 16,
            result_bits=256, work_bits=512, max_expansions=1 << 40, max_steps=1 << 40, time_limit_secs=None)


def term(t):
    """The fixtures' reference form ("x", "y", [OP, a, b]) as the engine's JSON form ("r0", "r1", ...)."""
    if isinstance(t, list):
        return [t[0], term(t[1]), term(t[2])]
    return {"n": "n", "x": "r0", "y": "r1"}[t]


def effect_of(kind, arity, terms):
    if kind == "query":
        return C.Effect.from_terms(arity, query=term(terms[0]), steps=STEPS)
    ups = [{"KEEP": "keep", "UNKNOWN": "unknown"}.get(h) if isinstance(h, str) and h.isupper() else term(h)
           for h in terms]
    return C.Effect.from_terms(arity, ups, steps=STEPS)


@pytest.fixture(scope="module")
def acquire_fixture():
    return json.load(open(ACQUIRE))


@pytest.fixture(scope="module")
def apply_fixture():
    return json.load(open(APPLY))


def test_every_acquisition_matches_the_fixture(acquire_fixture, apply_fixture):
    step1 = {e["op"]: e for e in apply_fixture["effects"]}
    swapped = 0
    for op in acquire_fixture["ops"]:
        r = op["result"]
        examples = []
        for x in op["examples"]:
            k = x["roles"]
            st = lambda m: [m.get(str(i), "absent") for i in range(k)]  # noqa: E731
            ex = {"n": x["n"], "before": st(x["before"])}
            ex.update({"answer": x["answer"]} if "answer" in x else {"after": st(x["after"])})
            examples.append(ex)
        a = C.acquire_effect(examples, **PLAN)
        assert a["found"] and a["status"] == "found", op["op"]
        assert a["kind"] == r["kind"] and a["arity"] == r["arity"], op["op"]
        assert a["hypotheses"] == [h.lower() if isinstance(h, str) and h.isupper() else term(h)
                                   for h in r["terms"]], op["op"]
        assert a["orientations"] == r["orientations"], op["op"]
        assert a["fitted"] == r["fitted"], op["op"]
        s1 = step1[op["op"]]
        assert a["effect"].id == effect_of(s1["kind"], s1["arity"], s1["terms"]).id, op["op"]
        assert a["effect"] == C.Effect.from_json({"effect": a["effect_json"], "capabilities": a["capabilities"]})
        swapped += sum(1 for o in a["orientations"] if o and o != sorted(o))
    assert len(acquire_fixture["ops"]) == 11
    assert swapped == 134


def transfer():
    return C.Effect.from_terms(2, [["ADD", "n", "r0"], ["SUB", "r1", "n"]], steps=STEPS)


def test_effect_json_identity_and_evaluate():
    e = transfer()
    doc = e.to_json()
    back = C.Effect.from_json(json.loads(json.dumps(doc)))
    assert back.id == e.id and back == e and len(e.id) == 64
    assert C.Effect.from_terms(2, [["SUB", "r1", "n"], ["ADD", "n", "r0"]], steps=STEPS).id != e.id
    assert e.evaluate(3, [5, 10], work=64, **ALU) == {"update": [8, 7]}
    with pytest.raises(C.EffectRefusal) as r:
        e.evaluate(None, [5, 10], work=64, **ALU)
    assert r.value.kind == "no_number"
    u = C.Effect.from_terms(1, ["unknown"], steps=STEPS)
    assert u.evaluate(1, [None], work=64, **ALU) == {"update": ["unknown"]}
    for bad in (dict(arity=1, updates=["keep"]), dict(arity=1, updates=[["ADD", "n", "r1"]]),
                dict(arity=1, updates=["keep"], query="n")):
        with pytest.raises(ValueError):
            C.Effect.from_terms(steps=STEPS, **bad)
    with pytest.raises(ValueError):
        C.Effect.from_json({"effect": doc["effect"], "capabilities": {}})


def test_acquisition_budgets_are_the_callers():
    ex = [{"n": 2, "before": [3], "after": [5]}, {"n": 4, "before": [1], "after": [5]}]
    a = C.acquire_effect(ex, **dict(PLAN, max_expansions=1))
    assert not a["found"] and a["status"].startswith("out_of_budget") and a["effect"] is None
    ok = C.acquire_effect(ex, **PLAN)
    assert ok["found"] and ok["hypotheses"] == [["ADD", "n", "r0"]]
    with pytest.raises(TypeError):
        C.acquire_effect(ex, ops=["ADD"])  # every bound is required


def test_only_an_acquired_effect_says_so():
    ex = [{"n": 2, "before": [3], "after": [5]}, {"n": 4, "before": [1], "after": [5]}]
    acquired = C.acquire_effect(ex, **PLAN)["effect"]
    assert (acquired.origin, transfer().origin) == ("acquired", "supplied")
    # loaded from a document, the same effect is supplied: a document cannot prove acquisition
    loaded = C.Effect.from_json(acquired.to_json())
    assert loaded == acquired and loaded.origin == "supplied"
