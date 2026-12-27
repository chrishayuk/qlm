"""A small native (format 3) model built from numpy arrays, for tests that need a model and not its numbers.

native(**change) gives what qlm.block.write_sections takes as native=...; written(folder) writes one and returns
its path. Six words (w0 to w5), no base, no published checkpoint and nothing downloaded.
"""
import os

import numpy as np
from qlm.block import write_sections

V, D, DQ = 6, 4, 3
Q1 = DQ + 1
POLICY_KEYS = ["search", "versions", "identity", "commit", "reweight", "wake", "retention"]
ENGINE = "c9c09c733f57f02dce696c392d7676f105fc29096f1d6823d17314a47733fcd1"
POPULATION = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f"
SOURCE = "3b1918968e63f92cdd8b7e0b8625d73867900bec9cc324ac34d384035f801c45"
CREATED = "2026-12-19T00:00:00Z"
SEQ = [0, 3, 1, 4, 2, V]  # END last (id V)


def native(**change):
    rng = np.random.default_rng(7)
    ein = rng.standard_normal((V + 2, D))
    ein[V] = 0.0  # END's row
    eq1 = np.hstack([ein[:, :DQ] / np.linalg.norm(ein[:, :DQ], axis=1, keepdims=True).clip(1e-12),
                     np.ones((V + 2, 1))])
    din = D * 2  # the current word's block and the attended block (no memory)
    arrays = {
        "ein": ein,
        "eq1": eq1,
        "m": 2.0 * rng.random((Q1, Q1)) + 0.3,
        "bb": rng.standard_normal(4),
        "w": rng.standard_normal((din + 1, V + 1)),
    }
    config = {"arm": "F1", "d": D, "dq": DQ, "top": 4, "bands": [1, 3, 7], "soft": 4, "use_att": True,
              "use_memory": False, "memory_semantics": 2,
              # the engine's AttentionConfig::to_json form of legacy(top=4)
              "attention": {"selection": "positive_top_k", "k": 4, "weighting": "damped", "temp": None,
                            "self": False, "start": False, "window": None}}
    n = {
        "vocab": [f"w{i}" for i in range(V)],
        "arrays": arrays,
        "ints": {},
        "config": config,
        "model_provenance": {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]},
        "policies": {k: None for k in POLICY_KEYS},
        "hashes": {"engine": ENGINE, "population": POPULATION},
    }
    for k, v in change.items():
        n[k] = v
    return n


def written(folder, name="model", **change):
    """Write the model into a new directory NAME of FOLDER; its path."""
    out = os.path.join(folder, name)
    write_sections(None, out, CREATED, provenance={}, native=native(**change))
    return out
