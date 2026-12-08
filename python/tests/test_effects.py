"""Effects from Python (qlm.capabilities): the engine's SEM-001 parity fixtures reproduced through the bindings
(every apply case and every acquisition result), refusal atomicity, the absent / unknown / value distinction,
versions, JSON round trip and identity. Self-contained: the fixtures are repository files.

    python -m pytest python/tests/test_effects.py
"""
import json
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

HERE = os.path.dirname(__file__)
APPLY = os.path.join(HERE, "../../crates/qlm-block/tests/fixtures/sem001_effects.json")
ACQUIRE = os.path.join(HERE, "../../crates/qlm-synth/tests/fixtures/sem001_effect_acquire.json")

STEPS = {"base": 16, "per_unit": 0, "max": 16}
ALU = dict(result_bits=256, work_bits=512, store_bits=1 << 16)
BOUNDS = dict(mode="supplied", region_nodes=8, region_edges=8, max_versions=16, work=64, **ALU)
PLAN = dict(ops=["ADD", "SUB"], max_size=2, max_terms=1000, max_orientations=2, steps=STEPS, store_bits=1 << 16,
            result_bits=256, work_bits=512, max_expansions=1 << 40, max_steps=1 << 40, time_limit_secs=None)
OBS = dict(mode="observed", op="stated", max_versions=16)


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


def graph():
    return G.Graph.typed(max_nodes=1024, max_edges=16)


def entities(g, before, arity):
    """One entity per role, each with its before-state observed (a missing key: absent; None: unknown)."""
    out = []
    for i in range(arity):
        e = g.add_node("entity", mode="observed", op="name")
        if str(i) in before:
            C.observe(g, e, before[str(i)], **OBS)
        out.append(e)
    return out


KINDS = ["sentence", "entity", "quantity", "collection", "event", "result", "goal", "capability"]
ATTRS = ["value", "unknown", "number"]
RELS = ["state_of", "version_of", "after", "derived_from", "role:0", "role:1"]


def fingerprint(g):
    """Everything observable that an application could write."""
    nodes = [(k, n) for k in KINDS for n in g.nodes_of(k)]
    return (g.open_regions(), [(k, n, g.provenance(n), [g.attr(n, a) for a in ATTRS], [g.edges(n, r) for r in RELS])
                               for k, n in nodes])


def state(v):
    return ("value", v) if v is not None else ("unknown", None)


def as_pair(s):
    return (s.kind, s.value)


@pytest.fixture(scope="module")
def apply_fixture():
    return json.load(open(APPLY))


@pytest.fixture(scope="module")
def acquire_fixture():
    return json.load(open(ACQUIRE))


def test_every_apply_case_matches_the_fixture(apply_fixture):
    effects = {e["op"]: effect_of(e["kind"], e["arity"], e["terms"]) for e in apply_fixture["effects"]}
    counts = {"update": 0, "answer": 0, "undefined": 0}
    for c in apply_fixture["cases"]:
        eff = effects[c["op"]]
        g = graph()
        ents = entities(g, c["before"], eff.arity)
        before = [as_pair(C.current_state(g, e)) for e in ents]
        print_ = fingerprint(g)
        exp = c["expected"]
        if exp is None:
            with pytest.raises(C.EffectRefusal) as r:
                C.apply_effect(g, eff, ents, c["n"], **BOUNDS)
            assert r.value.kind in ("unread", "negative"), c
            assert fingerprint(g) == print_, c
            counts["undefined"] += 1
            continue
        out = C.apply_effect(g, eff, ents, c["n"], **BOUNDS)
        now = [as_pair(C.current_state(g, e)) for e in ents]
        if "answer" in exp:
            assert out["value"] == exp["answer"] and g.kind(out["result"]) == "result", c
            assert now == before, c
            counts["answer"] += 1
        else:
            want = [state(exp["after"][str(i)]) if str(i) in exp["after"] else ("absent", None)
                    for i in range(eff.arity)]
            assert now == want, c
            assert g.kind(out["event"]) == "event", c
            assert g.provenance(out["event"])["by"] == eff.id
            counts["update"] += 1
    assert counts == {"update": 194, "answer": 55, "undefined": 191}
    assert len(effects) == 11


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


def test_absent_unknown_and_value_are_distinct():
    g = graph()
    a, b, c = (g.add_node("entity", mode="observed", op="name") for _ in range(3))
    C.observe(g, b, None, **OBS)
    C.observe(g, c, 0, **OBS)
    sa, sb, sc = (C.current_state(g, e) for e in (a, b, c))
    assert (sa.kind, sa.value) == ("absent", None)
    assert (sb.kind, sb.value) == ("unknown", None)
    assert (sc.kind, sc.value) == ("value", 0)
    assert len({sa, sb, sc}) == 3
    # an unread role reports which of the two it met
    for e, read in ((a, "absent"), (b, "unknown")):
        with pytest.raises(C.EffectRefusal) as r:
            C.apply_effect(g, transfer(), [e, c], 0, **BOUNDS)
        assert (r.value.kind, r.value.role, r.value.read) == ("unread", 0, read)


def test_a_refusal_leaves_the_graph_unchanged():
    g = graph()
    a, b = (g.add_node("entity", mode="observed", op="name") for _ in range(2))
    C.observe(g, a, 5, **OBS)
    C.observe(g, b, 2, **OBS)
    before = fingerprint(g)
    with pytest.raises(C.EffectRefusal) as r:  # b would go below zero
        C.apply_effect(g, transfer(), [a, b], 3, **BOUNDS)
    assert (r.value.kind, r.value.role) == ("negative", 1)
    assert fingerprint(g) == before
    with pytest.raises(C.EffectRefusal) as r:  # one entity bound to two roles
        C.apply_effect(g, transfer(), [a, a], 1, **BOUNDS)
    assert r.value.kind == "bindings" and fingerprint(g) == before
    with pytest.raises(C.EffectRefusal) as r:  # the region cannot hold the event
        C.apply_effect(g, transfer(), [a, b], 1, **dict(BOUNDS, region_nodes=2))
    assert r.value.kind == "state" and fingerprint(g) == before
    with pytest.raises(C.EffectRefusal) as r:  # the work bound
        C.apply_effect(g, transfer(), [a, b], 1, **dict(BOUNDS, work=1))
    assert r.value.kind == "budget" and fingerprint(g) == before
    with pytest.raises(C.EffectRefusal) as r:  # the history bound
        C.apply_effect(g, transfer(), [a, b], 1, **dict(BOUNDS, max_versions=1))
    assert (r.value.kind, r.value.role) == ("versions", 0) and fingerprint(g) == before


def test_an_event_versions_state_and_keeps_history():
    g = graph()
    a, b = (g.add_node("entity", mode="observed", op="name") for _ in range(2))
    first = C.observe(g, a, 5, **OBS)
    C.observe(g, b, 10, **OBS)
    out = C.apply_effect(g, transfer(), [a, b], 3, **BOUNDS)
    assert (C.current_state(g, a).value, C.current_state(g, b).value) == (8, 7)
    va = C.versions(g, a)
    assert va[0] == first and va[-1] == out["states"][0] and len(va) == 2
    assert g.edges(out["event"], "after") and g.attr(out["event"], "number") == 3
    assert g.attr(va[0], "value") == 5, "the earlier state stays addressable"
    q = C.Effect.from_terms(2, query=["SUB", "r0", "r1"], steps=STEPS)
    ans = C.apply_effect(g, q, [a, b], 0, **BOUNDS)
    assert ans["value"] == 1 and g.kind(ans["result"]) == "result"
    assert C.versions(g, a) == va, "a query writes no state"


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


def test_the_acquired_label_needs_an_acquired_effect():
    g = graph()
    a, b = (g.add_node("entity", mode="observed", op="name") for _ in range(2))
    C.observe(g, a, 5, **OBS)
    C.observe(g, b, 2, **OBS)
    supplied = transfer()
    assert supplied.origin == "supplied"
    before = fingerprint(g)
    with pytest.raises(ValueError, match="acquired"):
        C.apply_effect(g, supplied, [a, b], 1, **dict(BOUNDS, mode="acquired"))
    for mode in ("verified", "unverified-native"):
        with pytest.raises(ValueError):
            C.apply_effect(g, supplied, [a, b], 1, **dict(BOUNDS, mode=mode))
    assert fingerprint(g) == before
    ex = [{"n": 2, "before": [3], "after": [5]}, {"n": 4, "before": [1], "after": [5]}]
    acquired = C.acquire_effect(ex, **PLAN)["effect"]
    assert acquired.origin == "acquired"
    # loaded from a document, the same effect is supplied: a document cannot prove acquisition
    loaded = C.Effect.from_json(acquired.to_json())
    assert loaded == acquired and loaded.origin == "supplied"
    c = g.add_node("entity", mode="observed", op="name")
    C.observe(g, c, 3, **OBS)
    out = C.apply_effect(g, acquired, [c], 2, **dict(BOUNDS, mode="acquired"))
    assert g.provenance(out["event"])["mode"] == "acquired" and C.current_state(g, c).value == 5
