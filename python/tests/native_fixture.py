"""The small native (format 3) model the self-contained Python tests write and run: no published checkpoint, no
research data. Its parts are synthetic (a seeded generator); every test that needs a model takes it from here, so
there is one builder.

- native(words, **change): the model's parts, the dict qlm.block.write_sections(None, out, created, native=...) takes.
- written(folder, ...): that model written to a new directory; its path.
- composed(folder, words): the model with an exact memory mixed log-linearly as its composition's only stage (the one
  composition a native checkpoint written from Python admits); its path.
- spell_composition(model): an open vocabulary (spell) composed onto a loaded model in memory. A format 3 checkpoint
  does not yet hold a spell section, so the composition is built in memory (qlm.transitional.Composition).
"""
import os

import numpy as np
from qlm import transitional as T
from qlm.block import write_sections
from qlm.learn import ExactMemory

V, D, DQ = 6, 4, 3
Q1 = DQ + 1
POLICY_KEYS = ["search", "versions", "identity", "commit", "reweight", "wake", "retention"]
ENGINE = "c9c09c733f57f02dce696c392d7676f105fc29096f1d6823d17314a47733fcd1"
POPULATION = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f"
SOURCE = "3b1918968e63f92cdd8b7e0b8625d73867900bec9cc324ac34d384035f801c45"
CREATED = "2026-12-19T00:00:00Z"
SEQ = [0, 3, 1, 4, 2, V]  # END last (id V)


def native(words=None, **change):
    """The model's parts. WORDS: its vocabulary (w0 to w5 when not given); END's id is their number."""
    words = [f"w{i}" for i in range(V)] if words is None else list(words)
    v = len(words)
    rng = np.random.default_rng(7)
    ein = rng.standard_normal((v + 2, D))
    ein[v] = 0.0  # END's row
    eq1 = np.hstack([ein[:, :DQ] / np.linalg.norm(ein[:, :DQ], axis=1, keepdims=True).clip(1e-12),
                     np.ones((v + 2, 1))])
    din = D * 2  # the current word's block and the attended block (no memory)
    arrays = {
        "ein": ein,
        "eq1": eq1,
        "m": 2.0 * rng.random((Q1, Q1)) + 0.3,
        "bb": rng.standard_normal(4),
        "w": rng.standard_normal((din + 1, v + 1)),
    }
    config = {"arm": "F1", "d": D, "dq": DQ, "top": 4, "bands": [1, 3, 7], "soft": 4, "use_att": True,
              "use_memory": False, "memory_semantics": 2,
              # the engine's AttentionConfig::to_json form of legacy(top=4)
              "attention": {"selection": "positive_top_k", "k": 4, "weighting": "damped", "temp": None,
                            "self": False, "start": False, "window": None}}
    n = {
        "vocab": words,
        "arrays": arrays,
        "ints": {},
        "config": config,
        "model_provenance": {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]},
        "policies": {k: None for k in POLICY_KEYS},
        "hashes": {"engine": ENGINE, "population": POPULATION},
    }
    n.update(change)
    return n


def written(folder, name="model", **change):
    """Write the model into a new directory NAME of FOLDER, for another test that needs a model; its path."""
    out = os.path.join(folder, name)
    write_sections(None, out, CREATED, provenance={}, native=native(**change))
    return out


def composed(folder, words, name="composed"):
    """Write the model over WORDS with an exact memory, mixed log-linearly, as its composition's only stage (the one
    composition a native checkpoint written from Python admits), for another test of a composed session; its path.
    The memory's counts are synthetic."""
    v = len(words)
    stream = np.array([(i * 7 + i // 3) % (v + 1) for i in range(600)], np.int64)
    memory = ExactMemory(stream, v + 1, order=3, discount=0.75, floor=0.01)
    mixture = {"exact": {"kind": "log_linear", "k_base": 0.65, "w": 0.35, "floor": 1e-30}, "mask_terms": []}
    source = {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]}
    out = os.path.join(folder, name)
    write_sections(None, out, CREATED, provenance={k: source for k in ("exact_memory", "mixture", "composition")},
                   native=native(words), exact=memory, exact_prefix=[v], mixture=mixture,
                   composition=["exact_memory"])
    return out


ALPHABET = "abcdefghijklmnopqrstuvwxyz?"


def spell_composition(model, alphabet=ALPHABET):
    """An open vocabulary over MODEL's alphabetic words (its vocabulary must hold <unk>): the composition and its
    SpellVocab (whose spell(word) gives a spelled word's ids)."""
    v = model.engine.v
    unk = model.index["<unk>"]
    voc = T.SpellVocab(v + 1, unk, alphabet, alphabet.index("?"))
    ngram = T.CharNgram.count([w for w in model.vocab if w.isalpha()], 3, voc)
    cfg = {"version": 1, "end": v, "unk": unk, "stages": [], "top": [],
           "spell": {"symbols": alphabet, "fallback": alphabet.index("?"), "lam": "0.5", "half": "2.0", "beta": "1.0",
                     "max_len": 12}}
    return T.Composition(cfg, v + 1, char_ngram=ngram), voc
