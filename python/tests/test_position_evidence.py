"""Position evidence on a delivered graph, including spelling and historical token edits."""
import os

import numpy as np
import pytest

import qlm
from qlm import observe as E


@pytest.mark.skipif("QLM_DEL4_CK" not in os.environ, reason="requires a composed checkpoint")
def test_evidence():
    m = qlm.load(os.environ["QLM_DEL4_CK"], offline=True)
    s = m.session()
    assert s.evidence(0)["tokens"] == []
    s.push_text("Lily has a red ball.\nTom sees the ball")
    p = len(s.ids)
    distribution = s.next_log_probs()
    before = s.record()
    live = s.evidence(p)
    assert s.record() == before
    np.testing.assert_array_equal(distribution.view("u8"), s.next_log_probs().view("u8"))
    assert {"block", "story"} <= set(live["covered"])
    families = set(live["covered"]) | {f["family"] for f in live["refused"]}
    assert families == {
        "block", "story", "numeric", "copy", "value", "boolean", "after_answer", "in_word",
        "slot", "exact", "evidence", "base_readout", "mask_evidence", "spell", "operator",
    }
    assert len(live["covered"]) + len(live["refused"]) == len(families)
    assert {"family": "spell", "reason": "not_covered"} in live["refused"]
    assert {"family": "base_readout", "reason": "not_covered"} in live["refused"]
    for gap in live["uncovered_steps"]:
        assert isinstance(gap["index"], int) and gap["index"] >= 0
        if gap["family"] == "slot":
            assert gap["substage"] in {"read", "post"}
        assert gap["step"] and gap["policy_id"]
        assert {"family": gap["family"], "reason": gap["reason"]} in live["refused"]
    assert [t for n, t in live["tokens"]] == [s.graph().token(n) for n in s.graph().nodes_of("token")]
    assert all(r["candidates"] for r in live["reads"])
    for read in live["reads"]:
        total = np.zeros(len(read["retrieved"]))
        for term in read["terms"]:
            c = read["candidates"][term["candidate"]]
            start = c["offset"]
            total[start:start + len(c["value"])] += term["weight"] * np.array(c["value"])
        np.testing.assert_array_equal(total.view("u8"), np.array(read["retrieved"]).view("u8"))
    for decision in live["decisions"]:
        if decision["family"] == "evidence":
            terms = decision["terms"]
            sums = np.array(terms["bias"])
            for use in terms["uses"]:
                sums[use["word"]] += use["value"]
            sums += terms["topic"]
            np.testing.assert_array_equal(sums.view("u8"), np.array(terms["scores"]).view("u8"))
    s.push_text(" .")
    node = s.graph().nodes_of("token")[0]
    s.apply_graph_edit(E.TokenSet(node, m.index["tom"]))
    assert s.evidence(p) == live
    assert s.evidence(len(s.ids))["tokens"][0][1] == m.index["tom"]
    with pytest.raises(ValueError):
        s.evidence(len(s.ids) + 1)
    s = m.session()
    s.push_text("Question: Tom has 6 cats and 4 dogs. How many pets?\nAnswer:")
    s.next_log_probs()
    report = s.evidence(len(s.ids))
    # deferred commitment: the read selects and commits nothing; its offer is open, so nothing is held yet
    assert report["numeric"]["chosen"] is None
    assert s.reads()[-1]["committed"] == []
    assert report["numeric"]["policy_id"]
    incomplete = {"value", "boolean", "slot", "in_word", "after_answer"}
    assert incomplete.isdisjoint(report["covered"])
    assert all(r["family"] not in incomplete for r in report["decisions"])
    assert {"family": "value", "reason": "not_covered"} in report["refused"]
    assert all(r["policy_id"] for r in report["decisions"])
    s = m.session()
    pieces = m.encode("zxqvxxx")
    assert len(pieces) > 2
    for piece in pieces[:2]:
        s.push(piece, "observed")
    saved = s.record()
    spelling = s.evidence(len(s.ids))
    assert s.record() == saved
    assert {"numeric", "block", "story"}.isdisjoint(spelling["covered"])
    assert {"family": "spell", "reason": "not_covered"} in spelling["refused"]
    assert {"family": "base_readout", "reason": "not_at_position"} in spelling["refused"]
    assert {"family": "mask_evidence", "reason": "not_at_position"} in spelling["refused"]
    assert [r["family"] for r in spelling["uncovered_steps"]].count("spell") == 1
    distribution, streamed = s.next_with_evidence()
    assert streamed == spelling == s.evidence(len(s.ids))
    np.testing.assert_array_equal(distribution.view("u8"), s.next_log_probs().view("u8"))


@pytest.mark.skipif("QLM_DEL4_CK" not in os.environ, reason="requires a composed checkpoint")
def test_streamed_evidence_matches_historical():
    m = qlm.load(os.environ["QLM_DEL4_CK"], offline=True)
    live, ref = m.session(), m.session()
    for i, tok in enumerate(m.encode("Lily has three apples.\nTom has two.\nHow many altogether?\nZzxyz")):
        expected = ref.evidence(i)
        lp, report = live.next_with_evidence()
        assert report == expected
        np.testing.assert_array_equal(lp.view("u8"), ref.next_log_probs().view("u8"))
        assert live.push(int(tok), "observed") == ref.push(int(tok), "observed")
        assert live.evidence(i) == report
