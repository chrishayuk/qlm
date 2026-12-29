"""Test reference (not part of the package): the text layer "sentences/1" over a closed vocabulary, in Python, to
qualify the engine byte for byte (python/tests/test_text_layer.py). ``model_ids`` is ``qlm.Model.ids``; ``read_vocab``
reads ``vocab.txt``.

It mirrors q-lm-arch v6/engine_candidate.py's ``CandidateBackend.words/encode/decode``. It differs only in refusals:
unknown words without ``<unk>`` and ids outside 0..END, where the research code returns None or raises IndexError.
"""
import os
import re

from qlm import _engine

TERMINAL = {".", "!", "?"}
NO_SPACE_BEFORE = re.compile(r" ([.,!?;:%)'])")
NO_SPACE_AFTER = re.compile(r"([($]) ")


def sentence_words(text):
    """The words of ``text``, with None at each sentence end."""
    out = []
    ws = _engine.tokenize(text)
    for i, w in enumerate(ws):
        out.append(w)
        nxt = ws[i + 1] if i + 1 < len(ws) else None
        if w in TERMINAL and nxt is not None and nxt != '"':
            out.append(None)
        elif w == '"' and i > 0 and ws[i - 1] in TERMINAL and nxt is not None:
            out.append(None)
    return out


def base_decode(vocab, ids):
    """Base ids (0..V, END = V) to text: words joined with spaces, END a line break, no space before ``.,!?;:%)'``
    or after ``($``."""
    end = len(vocab)
    words = ["\n" if i == end else vocab[i] for i in ids]
    text = " ".join(words).replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")
    return NO_SPACE_AFTER.sub(r"\1", NO_SPACE_BEFORE.sub(r"\1", text))


class ClosedVocab:
    """Encode and decode over a closed vocabulary (``vocab``, ids 0..V-1; END = V): unknown words are ``<unk>``."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        self.END = len(vocab)
        self.unk = self.index.get("<unk>")

    def words(self, text):
        return sentence_words(text)

    def encode(self, text):
        out = []
        for w in sentence_words(text):
            if w is None:
                out.append(self.END)
            elif w in self.index:
                out.append(self.index[w])
            elif self.unk is None:
                raise ValueError(f"{w!r} is not in the vocabulary, which has no <unk>")
            else:
                out.append(self.unk)
        return out

    def decode(self, ids):
        ids = [int(t) for t in ids]
        bad = [t for t in ids if not 0 <= t <= self.END]
        if bad:
            raise ValueError(f"ids {bad[:5]} are outside 0..{self.END} (END = {self.END})")
        return base_decode(self.vocab, ids)


def model_ids(vocab, words):
    """The old ``qlm.Model.ids``: base ids of words (a string is tokenised), ``<unk>`` for unknown words."""
    index = {w: i for i, w in enumerate(vocab)}
    unk = index.get("<unk>")
    out = []
    for w in (_engine.tokenize(words) if isinstance(words, str) else list(words)):
        if w not in index and unk is None:
            raise ValueError(f"{w!r} is not in the vocabulary")
        out.append(index.get(w, unk))
    return out


def read_vocab(path):
    """The old ``qlm.Model``'s vocabulary: ``vocab.txt`` read beside the engine's verified open."""
    return open(os.path.join(path, "vocab.txt"), encoding="utf-8").read().splitlines()
