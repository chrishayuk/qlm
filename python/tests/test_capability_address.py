"""Capability addressing over the working graph's Capability nodes, from Python (C1): the nodes a library writes,
resolved to Invocables; records from the cycle's Accepted chains on training inputs; a fitted CapabilityAddress
(counted, class A) passed to run_cycle as the invoke scorer. Value-comparing goal tests here are ORACLES that produce
training derivations and evaluation controls, never inference."""
import json
import os

import pytest

from qlm import capabilities as C
from qlm import graph as G

FIX = os.path.join(os.path.dirname(__file__), "../../crates/qlm-synth/tests/fixtures/curriculum001-library.json")
REGION = dict(max_nodes=16, max_edges=16, max_dense_values=64)
NAMES = ["arithmetic.add", "arithmetic.double", "arithmetic.multiply", "arithmetic.square", "arithmetic.successor",
         "arithmetic.subtract", "arithmetic.quotient", "arithmetic.max2"]
PROGRAMS = {"x*x+1": lambda x: x * x + 1, "2x+1": lambda x: 2 * x + 1, "(x+1)^2": lambda x: (x + 1) ** 2}


def library():
    entries = json.load(open(FIX))["capabilities"]
    lib = C.Library()
    ids = {}
    for n in NAMES:
        ids[lib.add(json.dumps(entries[n]["operation"]))] = n
    return lib, ids


def task(lib, x):
    g = G.Graph.typed(max_nodes=100_000, max_edges=64)
    nodes = C.write_capability_nodes(g, lib)
    n = g.add_node("quantity", mode="observed", op="record")
    g.set_attr(n, "value", x)
    consts = [C.write_constant(g, 1), C.write_constant(g, 2)]
    goal = g.add_node("goal", mode="observed", op="record")
    cands = C.capability_candidates(g, lib, domain="non_negative_integers", work=1 << 12, store_bits=1 << 12)
    return g, nodes, [n], consts, goal, cands


def run(g, inputs, consts, goal, caps, address, want, top_caps, beam):
    inv = dict(caps=caps, address=address, bind=C.BindTable(0.5), top_caps=top_caps, max_operands=16,
               max_bindings=256, bindings="distinct", result_bits=4096, work_bits=8192)
    return C.run_cycle(g, inputs, consts, goal=goal,
                       goal_test=lambda i: "accept" if i["step_values"][0] == want else "continue",
                       invoke=inv, max_steps=2, beam=beam, max_branches=1, max_rejected_nodes=10_000,
                       max_expansions=[100_000] * 3, max_work=[1 << 40] * 3, kind_log_prior=[0.0] * 3,
                       region=REGION)


def records(lib, families):
    out = []
    for f in PROGRAMS.values():
        for x in [3, 4, 5]:
            g, _, inputs, consts, goal, cands = task(lib, x)
            n = len(cands["caps"])
            o = run(g, inputs, consts, goal, cands["caps"], [[0.0] * n], f(x), n, 10_000)
            accepted = [c for c in o["chains"] if c["verdict"] == "accept"]
            assert accepted
            for c in accepted:
                out += C.capability_records(g, c, inputs, consts, families=families, goal=goal)
    return out


def test_capability_nodes_are_the_candidates():
    lib, ids = library()
    g, nodes, *_, cands = task(lib, 3)
    assert len(nodes) == len(NAMES)
    assert cands["nodes"] == nodes and not cands["not_callable"]
    assert sorted(c.id for c in cands["caps"]) == sorted(ids)


def test_fit_from_accepted_chains_and_address_the_cycle():
    lib, ids = library()
    fam = list(C.CAPABILITY_FEATURE_FAMILIES)
    rs = records(lib, fam)
    table = C.fit_capability_address(rs, 0.5, families=fam)
    assert table.records == len(rs) and table.families == fam
    # deterministic and content-addressed; the JSON form round-trips with its id checked
    again = C.fit_capability_address(rs, 0.5, families=fam)
    assert again.content_id == table.content_id
    back = C.CapabilityAddress.from_json(table.to_json())
    assert back.content_id == table.content_id
    doc = json.loads(table.to_json())
    doc["smoothing"] = "0.25"
    with pytest.raises(ValueError, match="content id"):
        C.CapabilityAddress.from_json(json.dumps(doc))
    # held-out input, tight bounds (top_caps 2, beam 4): the fitted address reaches 2x+1 on it; a uniform one does not.
    # (The goal names no program here, so a first step is ranked by the training programs' frequencies: under these
    # bounds the other two programs are not reached either way; the Rust tests report the rates.)
    want = PROGRAMS["2x+1"](9)
    g, _, inputs, consts, goal, cands = task(lib, 9)
    assert run(g, inputs, consts, goal, cands["caps"], table, want, 2, 4)["status"] == "reached"
    g, _, inputs, consts, goal, cands = task(lib, 9)
    n = len(cands["caps"])
    assert run(g, inputs, consts, goal, cands["caps"], [[0.0] * n], want, 2, 4)["status"] != "reached"
    # scores are a distribution over the candidates
    import math
    f = C.capability_features(g, inputs, consts, families=fam, goal=goal)
    s = table.log_scores(f, [c.id for c in cands["caps"]])
    assert abs(sum(math.exp(x) for x in s) - 1.0) < 1e-9


def test_refusals():
    lib, _ = library()
    fam = list(C.CAPABILITY_FEATURE_FAMILIES)
    with pytest.raises(ValueError):
        C.fit_capability_address([], 0.5, families=fam)
    with pytest.raises(ValueError):
        C.fit_capability_address([(["n:1"], "ab" * 32)], 0.0, families=fam)
    with pytest.raises(ValueError, match="unknown feature family"):
        C.fit_capability_address([(["n:1"], "ab" * 32)], 0.5, families=["nope"])
    g, _, inputs, consts, goal, cands = task(lib, 3)
    with pytest.raises(ValueError, match="Accepted"):
        C.capability_records(g, {"verdict": "continue", "template": [], "results": []}, inputs, consts,
                             families=fam)
    # a Capability node naming a capability the library does not hold
    other = C.Library()
    other.add(json.dumps(json.load(open(FIX))["capabilities"]["arithmetic.monus"]["operation"]))
    C.write_capability_nodes(g, other)
    with pytest.raises(ValueError, match="does not hold"):
        C.capability_candidates(g, lib, domain="any", work=1, store_bits=1)
