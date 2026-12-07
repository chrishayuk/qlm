"""Q-LM: a statistical, graph-native language model, from Python.

Two layers:
- the engine (``qlm._engine``, Rust): every numerical step, the only implementation. Everything it
  exports is re-exported here, so research code keeps using ``qlm.BlockModel``, ``qlm.AttentionStep``
  and the rest unchanged;
- ``qlm.load`` and ``qlm.Model`` (this package): text in, words out, and the block's steps one call
  at a time so a forward pass can be written out and checked against the engine's own account.

    import qlm
    model = qlm.load("bc")                       # downloaded and verified once, then cached
    model.predict("the dog ran to the", top=3)   # [('park', 0.0988), ...]
"""
from ._engine import *  # noqa: F401,F403  (the engine's classes and functions, as before)
from ._engine import __version__, softmax, tokenize  # noqa: F401
from .model import Attention, Context, Model, Ranked, Row, load, pull  # noqa: F401
from .session import read_policies, register_read_policy  # noqa: F401
