"""The evidence of a position, on the small model that the Rust CLI fits: a read of it changes nothing, its terms make
the vectors that were retrieved, bit for bit, and a position keeps its evidence after an earlier word is edited.
Evidence of slots, spelling and numeric reads is the Rust tests' (tests/cases/row_evidence.rs, quantity_scorer.rs)."""
import numpy as np
import pytest

import qlm
from native_fixture import fitted
from qlm import observe as E


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return qlm.load(fitted(tmp_path_factory.mktemp("evidence")))


def same_bits(a, b):
    np.testing.assert_array_equal(np.asarray(a).view("u8"), np.asarray(b).view("u8"))


def read(model):
    s = model.session()
    s.push_text("the dog ran to the park . the cat")
    return s, len(s.ids)


def test_reading_evidence_changes_nothing(model):
    s, at = read(model)
    distribution, record = s.next_log_probs(), s.record()
    evidence = s.evidence(at)
    assert s.record() == record
    same_bits(distribution, s.next_log_probs())
    assert [t for _, t in evidence["tokens"]] == list(s.ids)
    assert s.evidence(0)["tokens"] == []
    with pytest.raises(ValueError):
        s.evidence(at + 1)


def test_every_family_is_covered_or_refused_and_none_is_both(model):
    s, at = read(model)
    s.next_log_probs()
    evidence = s.evidence(at)
    covered, refused = set(evidence["covered"]), [r["family"] for r in evidence["refused"]]
    assert {"block", "exact"} <= covered
    assert covered.isdisjoint(refused) and len(set(refused)) == len(refused)
    assert all(d["policy_id"] for d in evidence["decisions"])


def test_the_terms_make_what_was_retrieved(model):
    s, at = read(model)
    s.next_log_probs()
    reads = s.evidence(at)["reads"]
    assert reads and any(r["terms"] for r in reads)
    for r in reads:
        total = np.zeros(len(r["retrieved"]))
        for term in r["terms"]:
            c = r["candidates"][term["candidate"]]
            total[c["offset"]:c["offset"] + len(c["value"])] += term["weight"] * np.array(c["value"])
        same_bits(total, np.array(r["retrieved"]))


def test_a_position_keeps_its_evidence_after_an_earlier_word_is_edited(model):
    s, at = read(model)
    s.next_log_probs()
    evidence = s.evidence(at)
    s.push(model.index["sat"], "observed")
    cat = model.index["cat"]
    s.apply_graph_edit(E.TokenSet(s.graph().nodes_of("token")[1], cat))
    assert s.evidence(at) == evidence
    assert s.evidence(len(s.ids))["tokens"][1][1] == cat


def test_evidence_read_as_the_text_arrives_is_the_evidence_read_later(model):
    live, later = model.session(), model.session()
    for i, word in enumerate(model.encode("the dog saw the big cat . the mat")):
        expected = later.evidence(i)
        distribution, evidence = live.next_with_evidence()
        assert evidence == expected
        same_bits(distribution, later.next_log_probs())
        assert live.push(int(word), "observed") == later.push(int(word), "observed")
        assert live.evidence(i) == evidence
