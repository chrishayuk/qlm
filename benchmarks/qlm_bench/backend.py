"""Backends: the one thing the harness adapter needs from a model, a tokeniser and an incremental session.

The adapter (``lm.py``) is written once against this interface and used for QLM and, in the tests only, for a
reference model (GPT-2) whose results are compared with the harness's own Hugging Face implementation. That
comparison is what validates the adapter's request handling before any QLM number is accepted.

``QLMBackend`` uses only the public ``qlm`` package (``qlm.load``, ``BlockModel.story_session``); it never reads
engine internals.
"""
import re

import numpy as np

TERMINAL = {".", "!", "?"}
NO_SPACE_BEFORE = re.compile(r" ([.,!?;:%)'])")
NO_SPACE_AFTER = re.compile(r"([($]) ")


class QLMBackend:
    """A QLM checkpoint (published name or directory) as a harness backend.

    Text handling follows the training data (``qlm.tokenize``: lowercase words, numbers, single other
    characters). A sentence boundary (END) is inserted after ``.``, ``!`` or ``?`` (and a closing quote that
    follows it) when more text follows: QLM is trained on sentences, and END is part of how it represents text,
    so its probability is scored like any other token. A sentence-level checkpoint (no story memory) restarts at each
    END, so it cannot see earlier sentences; ``boundaries="none"`` (a labelled protocol variant) reads the whole text
    as one sentence, which lets attention reach it at the cost of inputs unlike the training data. Words outside the vocabulary become ``<unk>``; the adapter
    counts them, because a model scoring ``<unk>`` is scoring an easier string than the one asked for.
    """

    lossy_text = True  # lowercased and re-spaced: stop sequences are also matched on tokens

    def __init__(self, checkpoint, offline=True, boundaries="sentences"):
        if boundaries not in ("sentences", "none"):
            raise ValueError("boundaries is 'sentences' (END after each sentence, as in training) or 'none'")
        self.boundaries = boundaries
        import qlm

        self.qlm = qlm
        self.model = qlm.load(checkpoint, offline=offline)
        self.engine = self.model.engine
        self.END = self.model.END
        self.unk = self.model.index.get("<unk>")
        self.n_vocab = self.END + 1
        self.empty_context_prefix = []  # a QLM session starts at START: nothing to prepend
        self.checkpoint_id = self.model.id
        self.path = self.model.path

    def words(self, text):
        out = []
        ws = self.qlm.tokenize(text)
        for i, w in enumerate(ws):
            out.append(w)
            nxt = ws[i + 1] if i + 1 < len(ws) else None
            if self.boundaries == "none":
                continue
            if w in TERMINAL and nxt is not None and nxt != '"':
                out.append(None)
            elif w == '"' and i > 0 and ws[i - 1] in TERMINAL and nxt is not None:
                out.append(None)
        return out

    def encode(self, text):
        return [self.END if w is None else self.model.index.get(w, self.unk) for w in self.words(text)]

    def decode(self, ids):
        words = ["\n" if i == self.END else self.model.word(i) for i in ids]
        text = " ".join(words).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")
        return NO_SPACE_AFTER.sub(r"\1", NO_SPACE_BEFORE.sub(r"\1", text))

    def session(self, max_tokens):
        return QLMSession(self.engine.story_session(max_tokens, None))


class QLMSession:
    def __init__(self, inner):
        self.inner = inner

    def push(self, tok):
        return self.inner.push(int(tok))

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok))

    def next_log_probs(self):
        return np.asarray(self.inner.next_log_probs())
