"""The working graph's typed state, the addressing contract and capabilities on the graph, from Python (no research
data needed): each binding's contract, its error cases and its limits.

    python -m pytest python/tests/test_graph_state.py
"""
import json
import math
from fractions import Fraction

import pytest

from qlm.capabilities import Capability, Library, answer_values, call_operation, capability_id, derive_on_graph
from qlm.graph import Back, Follow, Graph, HasValue, Lift, LiftTable, LiftTyped, NodeRef, Same, StateError, normalise
from qlm.transitional import QuantityLexicon, QuantityState, derive

STEPS = {"base": 6, "per_unit": 4, "max": 1000}
# L(x, y) = x + y + 1 (qlm-synth's contract fixture)
PLUS1 = json.dumps({"frame": {"data": 3, "constants": [0, 1]},
                    "nodes": [["ADD", 0, 1, 2, 3, 3, [1, 1, 1]], ["ADD", 0, 0, 4, 3, 3, [2, 2, 2]]],
                    "interface": {"inputs": [1, 2], "output": 0, "steps": STEPS}})
# L(x) = x + x
DOUBLE = json.dumps({"frame": {"data": 2, "constants": [0, 1]}, "nodes": [["ADD", 0, 1, 1, 2, 2, [1, 1, 1]]],
                     "interface": {"inputs": [1], "output": 0, "steps": STEPS}})


# The supplied ADD operation's library entry: its content id (GOLDEN_ADD in crates/qlm-block/tests/supplied_set.rs).
SUPPLIED_ADD = "22d7919030f6d2c12e9d1e22723ca943b1f6fe394e2c846de6abf7fa1a60f3aa"

def typed(n=16, e=4):
    return Graph.typed(max_nodes=n, max_edges=e)


# --- typed state


def test_budgets_are_required_before_typed_writes():
    g = Graph([], [], [], 0)
    with pytest.raises(StateError, match="budgets"):
        g.add_node("entity", mode="observed", op="x")
    g.set_state_budgets(max_nodes=1, max_edges=1)
    assert g.add_node("entity", mode="observed", op="x") == 0
    assert issubclass(StateError, ValueError)


def test_node_budget_is_enforced_and_named():
    g = typed(n=2)
    g.add_node("entity", mode="observed", op="a")
    g.add_node("entity", mode="observed", op="b")
    with pytest.raises(StateError, match="max_nodes"):
        g.add_node("entity", mode="observed", op="c")


def test_tokens_are_not_typed_nodes_and_names_are_checked():
    g = typed()
    with pytest.raises(StateError):
        g.add_node("token", mode="observed", op="x")
    with pytest.raises(ValueError, match="unknown node kind"):
        g.add_node("thing", mode="observed", op="x")
    with pytest.raises(ValueError, match="unknown mode"):
        g.add_node("entity", mode="guessed", op="x")
    with pytest.raises(ValueError, match="model reference"):
        g.add_node("entity", mode="observed", op="x", by="abc")


def test_the_lexical_writer_alone_writes_forms_and_their_edges():
    g = typed()
    g.add(0)
    word, other = g.nodes_of("token")[0], g.add_node("entity", mode="observed", op="x")
    writes = [
        lambda: g.add_node("form", mode="observed", op="x"),
        lambda: g.add_edge(word, "lexical.form", other),
        lambda: g.set_edge(word, "lexical.form", other),
        lambda: g.remove_edges(word, "lexical.form"),
        lambda: g.set_attr(word, "lexical.state", 1),
        lambda: g.set_attr(word, "lexical.unresolved", 1),
    ]
    for write in writes:
        with pytest.raises(StateError, match="reserved lexical"):
            write()
    assert g.nodes_of("form") == [] and g.edges(word, "lexical.form") == []
    assert g.surface(word) is None


def test_kind_provenance_and_model_ref():
    g = typed()
    cid = capability_id(PLUS1)
    a = g.add_node("entity", mode="observed", op="name")
    r = g.add_node("result", mode="acquired", op="plus1", by=cid)
    assert g.kind(a) == "entity" and g.kind(r) == "result" and g.kind(99) is None
    assert g.nodes_of("result") == [r] and g.nodes_of("goal") == []
    assert g.provenance(a) == {"mode": "observed", "op": "name", "by": None}
    assert g.provenance(r) == {"mode": "acquired", "op": "plus1", "by": cid}
    assert g.provenance(99) is None
    g.set_provenance(a, mode="statistical", op="read")
    assert g.provenance(a)["mode"] == "statistical"
    with pytest.raises(StateError, match="no node"):
        g.set_provenance(99, mode="observed", op="x")
    g.set_model_ref(a, cid)
    assert g.model_ref(a) == cid and g.model_ref(r) is None


def test_exact_attributes_set_replace_and_index():
    g = typed()
    a, b, c = (g.add_node("quantity", mode="observed", op="record") for _ in range(3))
    g.set_attr(a, "value", 3)
    g.set_attr(b, "value", 3)
    g.set_attr(c, "value", Fraction(1, 3))
    assert g.with_attr("value", 3) == [a, b]
    assert g.attr(c, "value") == Fraction(1, 3) and isinstance(g.attr(c, "value"), Fraction)
    g.set_attr(b, "value", 4)  # replaces, and the index follows
    assert g.with_attr("value", 3) == [a] and g.with_attr("value", 4) == [b]
    assert g.attr(a, "unset") is None and g.with_attr("never", 3) == []
    g.set_attr(a, "flag", True)
    assert g.attr(a, "flag") is True and g.with_attr("flag", 1) == []  # a bool is not the integer 1
    big = 2 ** 100 + 7
    g.set_attr(a, "big", big)
    assert g.attr(a, "big") == big and g.with_attr("big", big) == [a]
    assert g.attr(a, "value") == 3 and isinstance(g.attr(a, "value"), int)
    with pytest.raises(StateError, match="no node"):
        g.set_attr(99, "value", 1)
    with pytest.raises(TypeError):
        g.set_attr(a, "value", 1.5)
    with pytest.raises(TypeError):
        g.set_attr(a, "value", "3")


def test_node_refs_are_shared_identity():
    g = typed()
    a = g.add_node("entity", mode="observed", op="x")
    b = g.add_node("entity", mode="observed", op="y")
    r = g.node_ref(b)
    assert isinstance(r, NodeRef) and r == NodeRef(r.raw) and hash(r) == hash(NodeRef(r.raw))
    assert g.resolve(r) == b and g.node_ref(99) is None and g.resolve(NodeRef(99)) is None
    g.set_attr(a, "points_to", r)  # a reference is an exact value
    assert g.attr(a, "points_to") == r and g.with_attr("points_to", r) == [a]


def test_edges_add_set_remove_incoming():
    g = typed(e=3)
    a, b, c = (g.add_node("entity", mode="observed", op=str(i)) for i in range(3))
    g.add_edge(a, "knows", b, 0.5)
    g.add_edge(a, "knows", c)
    assert g.edges(a, "knows") == [(b, 0.5), (c, 1.0)]
    assert g.incoming(b, "knows") == [a] and g.edges(a, "never") == [] and g.incoming(b, "never") == []
    g.set_edge(a, "knows", c, 2.0)  # overwrite: every `knows` edge out of a replaced by one
    assert g.edges(a, "knows") == [(c, 2.0)] and g.incoming(b, "knows") == []
    assert g.remove_edges(a, "knows") == 1 and g.edges(a, "knows") == [] and g.incoming(c, "knows") == []
    assert g.remove_edges(a, "never") == 0
    with pytest.raises(StateError, match="finite"):
        g.add_edge(a, "knows", b, math.inf)
    with pytest.raises(StateError, match="no node"):
        g.add_edge(a, "knows", 99)
    for _ in range(3):
        g.add_edge(a, "r", b)
    with pytest.raises(StateError, match="max_edges"):
        g.add_edge(a, "r", b)


# --- addressing


def test_regions_commit_the_closure_and_discard_the_rest():
    g = typed(8, 4)
    q = g.add_node("quantity", mode="observed", op="q")
    g.set_attr(q, "value", 3)
    start = g.open_region(max_nodes=8, max_edges=4)
    assert start == 1 and g.open_regions() == 1
    with pytest.raises(StateError, match="outside the open region"):
        g.set_attr(q, "value", 4)
    junk = g.add_node("result", mode="supplied", op="junk")
    a = g.add_node("result", mode="supplied", op="add")
    g.set_attr(a, "value", 5)
    g.add_edge(a, "derived_from", q, 1.0)
    goal = g.add_node("goal", mode="observed", op="question")
    g.add_edge(goal, "candidate", a, 0.5)
    with pytest.raises(ValueError, match="region is open"):
        g.add(1)
    assert g.commit_region([goal]) == {a: 1, goal: 2}
    assert junk == 1 and g.with_attr("value", 5) == [1]  # the kept `a` is compacted into the released id
    assert g.edges(2, "candidate") == [(1, 0.5)] and g.incoming(q, "derived_from") == [1]
    assert len(g) == 3 and g.open_regions() == 0
    g.open_region(max_nodes=2, max_edges=1)
    g.add_node("result", mode="supplied", op="x")
    g.discard_region()
    assert len(g) == 3
    with pytest.raises(ValueError, match="no region is open"):
        g.discard_region()


def test_typed_features_are_addressed_by_lift_typed_only():
    g = Graph.typed(max_nodes=4, max_edges=2)
    r0 = g.add_node("result", mode="supplied", op="a")
    r1 = g.add_node("result", mode="supplied", op="b")
    g.set_features(r0, "val", {5: 1.0})
    g.set_features(r1, "val", {5: 0.5, 6: 1.0})
    g.set_features(r0, "q", {3: 1.0})
    lift = LiftTable({(3, 5): 3.0, (3, 6): 2.0})
    assert LiftTyped("q", "val", lift).address(g, r0) == [(r1, 2.0)]
    assert Lift("q", "val", lift).address(g, r0) == []
    with pytest.raises(StateError):
        g.set_features(r0, "val", {1: float("nan")})


def test_exact_and_relational_addressing():
    g = typed()
    a, b, c = (g.add_node("entity", mode="observed", op=str(i)) for i in range(3))
    for n, name in ((a, "tom"), (b, "lily"), (c, "tom")):
        g.set_attr(n, "name", 1 if name == "tom" else 2)
    assert Same("name", "name").address(g, a) == [(c, 1.0)]  # every OTHER node with the same value
    assert HasValue("name", 2).address(g, a) == [(b, 1.0)]
    assert Same("missing", "name").address(g, a) == [] and HasValue("missing", 1).address(g, a) == []
    g.add_edge(a, "owns", b, 0.25)
    g.add_edge(a, "owns", c, 0.75)
    g.add_edge(a, "owns", b, 0.25)  # repeated targets merge, scores summed
    assert Follow("owns").address(g, a) == [(c, 0.75), (b, 0.5)]
    assert Back("owns").address(g, c) == [(a, 1.0)]
    assert Follow("never").address(g, a) == [] and Back("never").address(g, c) == []


def test_ties_are_broken_by_node_id():
    g = typed()
    a = g.add_node("entity", mode="observed", op="a")
    others = [g.add_node("entity", mode="observed", op=str(i)) for i in range(3)]
    for n in reversed(others):
        g.add_edge(a, "r", n, 1.0)
    assert Follow("r").address(g, a) == [(n, 1.0) for n in others]


def test_token_passes_and_reads_by_id_refuse_cleanly():
    lift = LiftTable({(5, 5): 2.0})
    g = Graph([["w", "w"]], [lift], [0] * 10, 9, p_uni=[0.1] * 10)
    g.set_state_budgets(max_nodes=4, max_edges=2)
    for t in (5, 3, 5):
        g.add(t)
    g.open_region(max_nodes=2, max_edges=1)
    for call in (g.run, g.dist, lambda: g.story_probs([1, 2])):
        with pytest.raises(ValueError, match="region is open"):
            call()
    assert len(g) == 3
    g.discard_region()
    assert g.run() and g.story_probs([5])
    # an id not in the graph reads as nothing, never a panic
    assert g.features(99, "w") == {} and g.discarded(99, "w") == 0.0 and g.successor(99) is None


def test_lift_addressing_on_token_nodes():
    # one pass (w, w): the token 5 at the current position addresses earlier 5s through the lift table
    lift = LiftTable({(5, 5): 2.0})
    g = Graph([["w", "w"]], [lift], [0] * 10, 9)
    for t in (5, 3, 5):
        g.add(t)
    got = Lift("w", "w", lift).address(g, 2)
    assert [n for n, _ in got] == [0] and got[0][1] > 0
    assert Lift("w", "w", LiftTable()).address(g, 2) == []


def test_normalise():
    xs = [(0, 3.0), (1, 1.0), (2, -1.0)]
    assert normalise(xs, "raw") == xs
    assert normalise(xs, "sum") == [(0, 0.75), (1, 0.25)]
    assert normalise(xs, "top_k", k=2) == xs[:2]
    sm = normalise(xs, "softmax", temperature=1.0)
    assert [n for n, _ in sm] == [0, 1, 2] and abs(sum(w for _, w in sm) - 1) < 1e-12
    assert normalise([], "softmax", temperature=1.0) == [] and normalise([(0, -1.0)], "sum") == []
    for x in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="not finite"):
            normalise([(0, 1.0), (1, x)], "raw")
    for bad in [dict(norm="softmax"), dict(norm="softmax", temperature=0.0), dict(norm="top_k"),
                dict(norm="raw", k=1), dict(norm="nope")]:
        with pytest.raises(ValueError):
            normalise(xs, **bad)


# --- capabilities


ALU = dict(result_bits=4096, work_bits=8192, store_bits=1 << 16)


def test_call_operation_and_its_errors():
    with pytest.raises(TypeError):
        call_operation(PLUS1, [3, 4], 1000)  # the bounds are required
    assert call_operation(PLUS1, [3, 4], 1000, **ALU)[0] == [8]
    with pytest.raises(ValueError):
        call_operation(PLUS1, [3], 1000, **ALU)  # wrong arity
    with pytest.raises(ValueError):
        call_operation(PLUS1, [3, 4], 1, **ALU)  # work spent
    with pytest.raises(ValueError):
        call_operation("{}", [1], 10, **ALU)


def test_library_is_content_addressed():
    lib = Library()
    i = lib.add(PLUS1)
    assert i == capability_id(PLUS1) and len(i) == 64
    assert lib.add(PLUS1) == i and len(lib) == 1  # the same program is stored once
    j = lib.add(DOUBLE)
    assert len(lib) == 2 and sorted(lib.ids()) == sorted([i, j]) and i in lib and "0" * 64 not in lib
    assert lib.call(i, [3, 4], 1000, **ALU)[0] == [8] and lib.call(j, [21], 1000, **ALU)[0] == [42]
    with pytest.raises(ValueError):
        lib.call("0" * 64, [1, 2], 1000, **ALU)
    with pytest.raises(ValueError):
        lib.call("not-an-id", [1, 2], 1000, **ALU)


def test_capability_contract():
    c = Capability(PLUS1, name="plus1", domain="any", work=100, store_bits=1 << 16)
    assert c.id == capability_id(PLUS1) and c.name == "plus1"
    with pytest.raises(ValueError, match="domain"):
        Capability(PLUS1, name="p", domain="reals", work=100, store_bits=1 << 16)
    with pytest.raises(ValueError, match="binary"):
        Capability(DOUBLE, name="double", domain="any", work=100, store_bits=1 << 16)


def lexicon():
    return QuantityLexicon(number_words={"two": "2"}, max_chars=400, prefixes=["$"], scale_after={},
                           sentence_end=["."], question_end=["?"], not_in_question=[], frame_labels=[], label_sep=":",
                           frame_window=200)


SEARCH = dict(ops=["ADD", "SUB"], beam=10, max_abs=None, bound_from=2, result_bits=4096, work_bits=8192,
              max_expansions=10_000, max_work=1 << 30)


def by_level(level, items):
    return [-float(level)] * len(items)


def derived(text, capabilities, depth=1):
    st = QuantityState(text.split(), lexicon(), result_bits=4096, work_bits=8192)
    d = derive(st, by_level, depth=depth, capabilities=capabilities, **SEARCH)
    return st, d


def on_graph(g, st, capabilities, depth=1):
    return derive_on_graph(g, st, by_level, depth=depth, capabilities=capabilities, **SEARCH)


def test_quantities_and_capability_results_on_the_graph():
    cap = Capability(PLUS1, name="plus1", domain="non_negative_integers", work=100, store_bits=1 << 16)
    st, d = derived("tom has 3 apples and two pears . how many ?", [cap])
    g = typed(n=100, e=100)
    recs, goal, on, nodes = on_graph(g, st, [cap])
    assert on.items == d.items and on.probs == d.probs  # deriving on the graph is the derivation
    assert len(recs) == 2 and len(nodes) == len(d) and g.kind(goal) == "goal"
    assert answer_values(g, goal) == d.values()  # the graph read equals the derivation set's
    assert [g.attr(r, "value") for r in recs] == [3, 2] and g.provenance(recs[0])["mode"] == "observed"
    by_cap = [n for n, it in zip(nodes, d.items) if it[1] == "plus1"]
    assert by_cap and all(g.attr(n, "value") == 6 for n in by_cap)
    for n in by_cap:
        assert g.kind(n) == "result" and g.provenance(n) == {"mode": "acquired", "op": "plus1", "by": cap.id}
        assert sorted(t for t, _ in g.edges(n, "derived_from")) == recs
    alu = [n for n, it in zip(nodes, d.items) if it[1] == "ADD"]
    # one operation identity (T1.2a): a supplied Result names its supplied entry's content id, as an acquired one does
    by = {g.provenance(n)["by"] for n in alu}
    assert alu and all(g.provenance(n)["mode"] == "supplied" for n in alu)
    assert by == {SUPPLIED_ADD}  # the supplied ADD entry's content id (pinned in crates/qlm-block/tests/supplied_set.rs)
    assert HasValue("value", 6).address(g, goal) == [(n, 1.0) for n in by_cap]


def test_capability_outside_its_domain_gives_no_derivation():
    cap = Capability(PLUS1, name="plus1", domain="non_negative_integers", work=100, store_bits=1 << 16)
    st, d = derived("it was 3 and then -2 . how many ?", [cap])
    assert [r[0] for r in st.records] == ["3", "-2"]
    assert not any(it[1] == "plus1" for it in d.items)  # refused outside its domain, never guessed
    anywhere = Capability(PLUS1, name="plus1", domain="any", work=100, store_bits=1 << 16)
    _, d = derived("it was 3 and then -2 . how many ?", [anywhere])
    assert [it[3] for it in d.items if it[1] == "plus1"] == ["2", "2"]


def test_deriving_on_the_graph_respects_budgets():
    st, _ = derived("tom has 3 apples and two pears . how many ?", [])
    with pytest.raises(StateError, match="max_nodes"):
        on_graph(typed(n=2, e=100), st, [])
    with pytest.raises(StateError, match="budgets"):
        on_graph(Graph([], [], [], 0), st, [])


@pytest.mark.parametrize("nodes", range(1, 8))
def test_derivation_reserves_only_the_unused_nodes(nodes):
    st, d = derived("tom has 3 apples and two pears . how many ?", [])
    g = typed(n=nodes + 1, e=100)
    prior = g.add_node("entity", mode="observed", op="prior")
    ref = g.node_ref(prior)
    for _ in range(2):
        if nodes < 7:
            error = StateError if nodes < 3 else ValueError
            with pytest.raises(error, match="max_nodes" if nodes < 3 else "Full"):
                on_graph(g, st, [])
            assert len(g) == 1
            assert not HasValue("value", 3).address(g, prior)
        else:
            recs, goal, on, items = on_graph(g, st, [])
            assert recs == [1, 2] and goal == 3 and len(g) == 8
            assert set(items) == {1, 2, 4, 5, 6, 7}
            assert on.items == d.items and answer_values(g, goal) == d.values()
            break
    assert g.open_regions() == 0 and g.resolve(ref) == prior
    assert g.provenance(prior)["op"] == "prior"


def test_candidate_edges_and_results_are_published_together():
    st, d = derived("tom has 3 apples and two pears . how many ?", [])
    g = typed(n=7, e=5)
    with pytest.raises(ValueError, match="max_edges"):
        on_graph(g, st, [])
    assert len(g) == 0 and g.open_regions() == 0
    g.set_state_budgets(max_nodes=7, max_edges=6)
    _, goal, _, _ = on_graph(g, st, [])
    assert len(g.edges(goal, "candidate")) == 6
    assert answer_values(g, goal) == d.values()


def test_derivation_preserves_parent_region_and_retry_capacity():
    st, d = derived("tom has 3 apples and two pears . how many ?", [])
    g = typed(n=7, e=100)
    _, first, _, _ = on_graph(g, st, [])
    old = g.node_ref(first)
    assert g.open_region(max_nodes=7, max_edges=100) == 7

    def reject(level, items):
        if level > 0:
            raise RuntimeError("refused after operands")
        return by_level(level, items)

    for work, policy, error, message in [
        (0, by_level, ValueError, "max_expansions"),
        (1, by_level, ValueError, "Spent"),
        (2, by_level, ValueError, "Spent"),
        (3, by_level, ValueError, "Spent"),
        (4, reject, RuntimeError, "refused after operands"),
    ]:
        with pytest.raises(error, match=message):
            derive_on_graph(g, st, policy, depth=1, **dict(SEARCH, max_work=work))
        assert len(g) == 7 and g.open_regions() == 1
        assert g.resolve(old) == first and answer_values(g, first) == d.values()
        assert [n for n, _ in HasValue("value", 3).address(g, first)] == [0]

    recs, goal, on, _ = derive_on_graph(g, st, by_level, depth=1, **dict(SEARCH, max_work=4))
    assert recs == [7, 8] and goal == 9 and len(g) == 14
    assert on.probs == d.probs and answer_values(g, goal) == d.values()
    g.discard_region()
    assert len(g) == 7 and g.open_regions() == 0 and g.resolve(old) == first
    assert answer_values(g, first) == d.values()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_exhausted_program_names_are_typed_refusals():
    from qlm.graph import Program
    from qlm.learn import count_lift

    ops = [[f"q{i}", f"k{i}"] for i in range(16384)]
    lifts = [LiftTable()] * len(ops)
    for constructor in (Graph, Program):
        with pytest.raises(StateError, match="budget: type names"):
            constructor(ops, lifts, [], 0)
        constructor(ops[:-1], lifts[:-1], [], 0)
    for parallel in (False, True):
        with pytest.raises(StateError, match="budget: type names"):
            count_lift([], ops[:-1], lifts[:-1], "w", "unseen", [], 0, parallel=parallel)


def test_derivation_declares_all_names_before_writing_records():
    ops = [[f"q{i}", f"k{i}"] for i in range(16379)]
    g = Graph(ops, [LiftTable()] * len(ops), [], 0)
    g.set_state_budgets(max_nodes=100, max_edges=100)
    st = QuantityState("3 apples and two pears . how many ?".split(), lexicon(),
                       result_bits=4096, work_bits=8192)
    for _ in range(2):
        with pytest.raises(StateError, match="budget: type names"):
            on_graph(g, st, [])
        assert len(g) == 0 and g.open_regions() == 0
    # The 16 free names suffice for a records-only run after either refusal.
    recs, _, _, _ = on_graph(g, st, [], depth=0)
    assert len(recs) == 2
