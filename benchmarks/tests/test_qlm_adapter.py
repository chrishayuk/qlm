"""The QLM adapter's contract: text handling, scoring equal to the engine's own session, the out-of-vocabulary
policy, greedy generation and its refusals. Needs the published FR checkpoint cached (``qlm.pull("fr")`` once).

    .venv/bin/python -m pytest tests/test_qlm_adapter.py
"""
import math

import numpy as np
import pytest
from lm_eval.api.instance import Instance

from qlm_bench.backend import QLMBackend
from qlm_bench.lm import BackendLM


@pytest.fixture(scope="module")
def b():
    return QLMBackend("fr")


@pytest.fixture()
def lm(b):
    return BackendLM(b, max_gen_toks=40)


def ll(lm, ctx, cont):
    return lm.loglikelihood([Instance("loglikelihood", None, (ctx, cont), 0)])[0]


def test_sentence_boundaries(b):
    assert b.words("the dog ran. the cat sat.") == ["the", "dog", "ran", ".", None, "the", "cat", "sat", "."]
    assert b.words('she said, "hi!" then') == ["she", "said", ",", '"', "hi", "!", '"', None, "then"]
    assert b.encode("ran.")[-1] != b.END  # no END after the last sentence


def test_decode_round_trip(b):
    assert b.decode(b.encode("the dog ran. the cat sat, too.")) == "the dog ran.\nthe cat sat, too."


def test_encode_pair_moves_trailing_space(lm):
    ctx, cont = lm.encode_pair("the dog ran to the ", "park")
    assert lm.backend.decode(ctx) == "the dog ran to the" and lm.backend.decode(cont) == "park"


def test_loglikelihood_equals_engine_session(b, lm):
    ctx, cont = "the dog wanted to play. the dog ran to the", " park."
    got, _ = ll(lm, ctx, cont)
    c, k = lm.encode_pair(ctx, cont)
    s = b.engine.story_session(100, None)
    for t in c:
        s.push_unscored(t)
    want = sum(s.push(t) for t in k)
    assert abs(got - want) < 1e-12


def test_greedy_flag(b, lm):
    ctx = "the dog ran to the"
    s = b.engine.story_session(100, None)
    for t in b.encode(ctx):
        s.push_unscored(t)
    best = b.model.word(int(np.argmax(s.next_log_probs())))
    assert ll(lm, ctx, " " + best)[1] is True
    worst = b.model.word(int(np.argmin(s.next_log_probs()[: b.END])))
    assert ll(lm, ctx, " " + worst)[1] is False


def test_unknown_word_is_impossible(b, lm):
    assert "nephew" not in b.model.index
    assert ll(lm, "he is my", " nephew") == (-math.inf, False)
    assert lm.stats.impossible_continuations == 1
    literal = BackendLM(b, unk_continuation="score")
    assert math.isfinite(ll(literal, "he is my", " nephew")[0])
    with pytest.raises(ValueError):
        BackendLM(b, unk_continuation="maybe")


def test_rolling_scores_every_token(b, lm):
    text = "the dog ran. the cat sat."
    got = lm.loglikelihood_rolling([Instance("loglikelihood_rolling", None, (text,), 0)])[0]
    s = b.engine.story_session(100, None)
    assert abs(got - sum(s.push(t) for t in b.encode(text))) < 1e-12


def test_generation_is_greedy_and_deterministic(lm):
    a = lm.generate("once upon a time", {"until": ["zzz"]})
    assert a == lm.generate("once upon a time", {"until": ["zzz"]})
    assert lm.stats.generated_tokens == 80  # 40 each: max_gen_toks respected


def test_generation_stops_on_token_sequence(b, lm):
    full = lm.generate("once upon a time", {"until": ["zzz"]})
    stop = full.split()[3]  # a later word of the greedy continuation
    cut = lm.generate("once upon a time", {"until": [stop.capitalize()]})  # lowercased by QLM: matched on tokens
    assert stop not in cut.split()[3:] and full.startswith(cut.rstrip())


def test_generation_keeps_the_separating_space(b, lm):
    """bAbI compares the generation literally with " {{answer}}": the continuation text starts with the space that
    separates it from the context, as a Hugging Face continuation token's does."""
    ctx = "Passage: Mary went to the garden.\nQuestion: Where is Mary?\nAnswer:"
    text = lm.generate(ctx, {"until": ["\n", "Passage:"]})
    assert text.strip()[:1].isalpha() and text.startswith(" ")  # a word: separated from "Answer:" by its space
    assert lm.generate("once upon a time", {"until": ["zzz"]}).startswith(",")  # punctuation attaches, as decoded


@pytest.mark.parametrize("bad", [{"do_sample": True}, {"temperature": 0.7}, {"num_beams": 4}])
def test_generation_refuses_unsupported_options(lm, bad):
    with pytest.raises(ValueError):
        lm.generate("once upon a time", {"until": ["\n"], **bad})


def test_shared_context_fast_path_equals_exact_path(b):
    ctxs = ["mary went to the garden. john went to the kitchen. where is mary?\nanswer:", "the dog ran to the"]
    conts = [" garden", " kitchen", " park", " nephew", " big dog", " ."]
    reqs = [Instance("loglikelihood", None, (c, x), i) for i, (c, x) in enumerate((c, x) for c in ctxs for x in conts)]
    fast = BackendLM(b, share_context=True).loglikelihood(reqs)
    exact = BackendLM(b, share_context=False).loglikelihood(reqs)
    assert len(fast) == len(exact) == 12
    for (a, ga), (e, ge) in zip(fast, exact):
        assert (a == e or abs(a - e) < 1e-12) and ga == ge
