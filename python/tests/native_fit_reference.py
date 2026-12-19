"""Verification only. These checks take completed estimates and return no model data."""
import numpy as np
import qlm
from qlm.learn import linear_nll_grad_l2


def check_readout(model, train, end, weights, info, check):
    # A frozen N0a base has no story memory. A per-sentence array reference
    # cannot validate a model that carries story state between sentences.
    states, targets = model.states([s + [end] for doc in train for s in doc])
    objective, _ = linear_nll_grad_l2(states, np.asarray(targets, dtype=np.int64), weights, .1, .1)
    check(abs(info["nll"] - objective) < 1e-10 and info["positions"] == 10, "live graph readout and targets")


def check_reload(fitted, corpus, end, report, check):
    observed = []
    for doc in corpus:
        live = qlm.Model(fitted).session()
        for sentence in doc:
            observed.extend(live.push(t) for t in sentence + [end])
    check(abs(report["nll"] + np.mean(observed)) < 1e-12, "every position contributes to reloaded session NLL")
