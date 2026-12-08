"""A q-lm-arch candidate composed natively by the engine, as a qlm-bench backend.

    qlm_bench.run --model backend --loader .../python/research/arch_backend.py:load --checkpoint SPEC.json

`load(spec)` builds the composition with arch_candidate (data from the research artifacts; every
prediction is the engine's). Text handling is the research backends' own, unchanged:
words as v6/engine_candidate.CandidateBackend (BENCH-001's QLMBackend), encode / decode as
v6/openvocab.OVBackend (base ids, unknown words spelled SPELL c1 .. ck EOW).
The research stack itself is not loaded.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if not os.environ.get("QLM_ARCH"):  # engine code does not default to a research worktree
    raise RuntimeError("QLM_ARCH is not set: set it to the q-lm-arch checkout (candidate specs, v6/)")
ROOT = os.path.abspath(os.path.expanduser(os.environ["QLM_ARCH"]))
sys.path.insert(0, os.path.join(ROOT, "v6"))
import arch_candidate as AC  # noqa: E402
import engine_candidate as EC  # noqa: E402
import openvocab as OV  # noqa: E402


class _Text(EC.CandidateBackend):
    """The base text layer (CandidateBackend's words / decode) without its engine session."""

    def __init__(self, model):  # noqa: D107 (CandidateBackend.__init__ would build the model again)
        import qlm
        self.qlm, self.model = qlm, model
        self.END, self.unk = model.END, model.index.get("<unk>")


class NativeBackend:
    lossy_text = True
    # openvocab's text handling, unchanged
    base_id, spell, encode, decode = OV.OVBackend.base_id, OV.OVBackend.spell, OV.OVBackend.encode, OV.OVBackend.decode

    def __init__(self, spec_path):
        p = spec_path if os.path.isabs(spec_path) else os.path.join(ROOT, spec_path)
        self.cand = AC.load(ROOT, p)
        m = self.cand.model
        self.inner = _Text(m)
        self.inner_words = self.inner.words
        self.base_index = m.index
        self.END, self.unk = m.END, m.index.get("<unk>")
        self.empty_context_prefix = []
        self.V = m.END + 1
        self.SPELL, self.EOW, self.C0 = self.V, self.V + 1, self.V + 2
        self.n_vocab = self.cand.composition.n_vocab
        if self.n_vocab != self.C0 + len(OV.SYMS):
            raise ValueError("the composition's extended vocabulary is not openvocab's")
        self.checkpoint_id = f"native:{os.path.basename(p)}@{m.id[:12]}"
        self.path = p

    def words(self, text):
        return self.inner_words(text)

    def session(self, max_tokens):
        return _Session(self.cand.session(max_tokens))


class _Session:
    def __init__(self, inner):
        self.inner = inner

    def push(self, tok):
        return self.inner.push(int(tok))

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok))

    def next_log_probs(self):
        return np.asarray(self.inner.next_log_probs())


def load(spec_path):
    return NativeBackend(spec_path)
