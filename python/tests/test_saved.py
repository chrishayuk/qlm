"""A model that `qlm fit` saved, opened from Python: what its record says it measured is measured again here, from the
engine's states and sessions, over the corpus the test itself wrote.

    python -m pytest python/tests/test_saved.py
"""
import numpy as np
import pytest

import qlm
from native_fixture import PARK, PLAY, WORDS, fitted

END = len(WORDS)
LINES = {"readout": [PLAY, PARK, PLAY], "heldout": [PARK, PLAY]}  # native_fixture.fitted's splits; two stories fit the mixture
PENALTY = 1e-3


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    return fitted(tmp_path_factory.mktemp("saved"))


def sentences(story):
    return [[WORDS.index(w if w in WORDS else "<unk>") for w in line.split()] + [END] for line in story.splitlines()]


def test_a_model_opens_at_its_newest_revision_and_by_name(place):
    newest = qlm.load(place)
    named = qlm.load(f"{place}@{newest.id}")
    assert named.id == newest.id and named.vocab == newest.vocab == WORDS
    assert np.array_equal(named.engine.readout(), newest.engine.readout())
    for wrong in (f"{place}@{'0' * 64}", place + "-absent"):
        with pytest.raises(ValueError):
            qlm.load(wrong)


def test_it_says_where_it_comes_from(place):
    p = qlm.load(place).saved.provenance
    assert p["entry_point"] == "qlm fit" and p["earlier"] == [] and p["label"] is None
    assert set(p["records"]) == {"model", "exact_memory", "mixture", "composition"}
    assert all(r["writer"] and r["sources"] for r in p["records"].values())


def test_the_readout_reaches_the_objective_its_record_gives(place):
    m = qlm.load(place)
    states, targets = m.engine.states([s for story in LINES["readout"] for s in sentences(story)])
    value, _ = qlm.learn.linear_nll_grad_l2(states, np.asarray(targets, dtype=np.int64), m.engine.readout(), PENALTY,
                                            PENALTY)
    recorded = m.saved.provenance["records"]["model"]["readout"]
    assert recorded["positions"] == len(targets)
    assert abs(value - float(recorded["objective"])) < 1e-10


def test_the_mixture_reaches_the_objective_its_record_gives(place):
    m = qlm.load(place)
    log_probs = []
    for story in LINES["heldout"]:
        session = m.session()
        log_probs += [session.push(t) for s in sentences(story) for t in s]
    recorded = m.saved.provenance["records"]["mixture"]["fit"]
    assert abs(float(recorded["objective"]) + np.mean(log_probs)) < 1e-12
