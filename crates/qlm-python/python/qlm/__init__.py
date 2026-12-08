"""Q-LM: a statistical, graph-native language model, from Python.

The stable API (``qlm.__all__``): text in, words out.

    import qlm
    model = qlm.load("bc")                       # downloaded and verified once, then cached
    model.predict("the dog ran to the", top=3)   # [('park', 0.0988), ...]
    ids = model.encode("the dog ran ."); model.decode(ids)
    s = model.session()                          # a checkpoint with a composition section: push_text, generate

The engine (``qlm._engine``, Rust) does every numerical step; this package wraps it, one submodule per concept of
the architecture:

- ``qlm.graph``: state and addressing (the working graph, typed state, the addressing contract);
- ``qlm.capabilities``: transformation by acquired capabilities, executed exactly (traced per step on request), and
  effects: capabilities whose output is a new version of working-graph state;
- ``qlm.block``: the embedding-native block's steps, sessions and checkpoints;
- ``qlm.learn``: learning (readout fits, local credit, EM, counting), separate from inference;
- ``qlm.observe``: metrics, run directories, file identity;
- ``qlm.transitional``: the per-mechanism sessions the convergence will replace (no new private state there).

Every name of the engine is exposed in exactly one of these (or here). Top-level access to a moved name
(``qlm.BlockModel``) still works for one release, with a DeprecationWarning naming its new home.
"""
import importlib as _importlib
import warnings as _warnings

from ._engine import ENGINE_REVISION, __version__, softmax, tokenize
from .model import Attention, Context, Model, Ranked, Row, load, pull

__all__ = ["load", "pull", "Model", "Attention", "Context", "Ranked", "Row", "tokenize", "softmax",
           "__version__", "ENGINE_REVISION"]

SUBMODULES = ("graph", "capabilities", "block", "learn", "observe", "transitional")

from . import block, capabilities, graph, learn, observe, transitional  # noqa: E402,F401

_MOVED = {n: m for m in SUBMODULES for n in _importlib.import_module(f"{__name__}.{m}").__all__}


def __getattr__(name):
    """A moved name, from its new module, with a DeprecationWarning (kept for one release)."""
    m = _MOVED.get(name)
    if m is None:
        raise AttributeError(f"module 'qlm' has no attribute {name!r}")
    _warnings.warn(f"qlm.{name} is deprecated; use qlm.{m}.{name}", DeprecationWarning, stacklevel=2)
    return getattr(globals()[m], name)


def __dir__():
    return sorted(set(globals()) | set(_MOVED))
