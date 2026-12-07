"""Adapter validation: ``BackendLM`` driving GPT-2 equals the harness's own ``HFLM`` on real task requests
(ARC-Easy log-likelihoods, GSM8K 5-shot greedy generations). Slow (downloads GPT-2 and the datasets once):

    QLM_BENCH_REFERENCE=1 .venv/bin/python -m pytest tests/test_reference_parity.py
"""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("QLM_BENCH_REFERENCE") != "1", reason="set QLM_BENCH_REFERENCE=1")


def requests(task, n, lm):
    from lm_eval.tasks import TaskManager, get_task_dict

    t = get_task_dict([task], TaskManager())[task]
    t.build_all_requests(limit=n, rank=0, world_size=1)
    return list(t.instances)


@pytest.fixture(scope="module")
def pair():
    from lm_eval.models.huggingface import HFLM

    from qlm_bench.lm import BackendLM
    from tests.reference_backend import HFBackend

    ref = HFLM(pretrained="gpt2", device="cpu", batch_size=1, dtype="float32")
    return ref, BackendLM(HFBackend("gpt2"))


def test_loglikelihood_matches_hflm(pair):
    ref, ours = pair
    reqs = requests("arc_easy", 10, ref)
    a, b = ref.loglikelihood(reqs), ours.loglikelihood(reqs)
    assert len(a) == len(b) == len(reqs)
    for (la, ga), (lb, gb) in zip(a, b):
        assert abs(la - lb) < 1e-3 and ga == gb


def test_generation_matches_hflm(pair):
    ref, ours = pair
    from lm_eval.api.instance import Instance

    reqs = [Instance("generate_until", r.doc, (r.args[0], {**r.args[1], "max_gen_toks": 64}), r.idx)
            for r in requests("gsm8k", 3, ref)]
    a, b = ref.generate_until(reqs), ours.generate_until(reqs)
    assert a == b, list(zip(a, b))


def test_rolling_matches_hflm(pair):
    ref, ours = pair
    from lm_eval.api.instance import Instance

    texts = ["Once upon a time there was a little dog. He liked to run in the park.", "The sun is hot."]
    reqs = [Instance("loglikelihood_rolling", None, (t,), i) for i, t in enumerate(texts)]
    assert np.allclose(ref.loglikelihood_rolling(reqs), ours.loglikelihood_rolling(reqs), atol=1e-3)
