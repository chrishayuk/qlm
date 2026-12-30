"""``qlm.load`` and ``qlm.Model``: a saved model with text in and words out, and the block's steps one call at a
time. Every number comes from the engine (``qlm._engine``), the conversion between text and ids too (the model's
text layer, ``Model.text``); this module only composes the engine's steps.

The forward pass for the next word after a text, written out (see examples/attention_by_hand.py):

    ctx      = model.context(text)                    # the earlier words, the current word, distances
    q        = model.query(ctx.current)               # the current word's addressing vector
    K        = model.keys(ctx.words)                  # the earlier words' addressing vectors
    scores   = (model.content_scores(q, K)            # q M k
                + model.distance_scores(ctx.distances)            # by distance band
                + model.query_distance_scores(q, ctx.distances))  # by band, depending on the query
    weights  = model.attention_rule(scores)           # the model's rule, e.g. softmax
    read     = model.read(ctx.words, weights)         # sum of weight x value
    state    = model.state(ctx.current, read)         # [embedding of the current word; read]
    probs    = qlm.softmax(model.readout(state))
"""
import os
from dataclasses import dataclass

import numpy as np

from . import _engine


def _cache():
    return os.environ.get("QLM_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "qlm")


def pull(name, dir=None, registry=None, verbose=True):
    """Download published checkpoint ``name`` (or re-verify an existing copy) into ``dir`` (default the cache,
    ``$QLM_HOME`` or ``~/.cache/qlm``); returns its path. With ``verbose``, prints the verified checkpoint id and
    its licence and attribution."""
    dir = dir or os.path.join(_cache(), name)
    path, cid, licence, attribution = _engine.pull(name, dir, registry)
    if verbose:
        print(f"qlm: {name}: checkpoint {cid} verified at {path}")
        print(f"qlm: licence: {licence}; attribution: {attribution}")
    return path


def load(place):
    """The model saved at PLACE: ``PATH`` for its newest revision, or ``PATH@REVISION``."""
    return Model(place)


class Ranked(list):
    """A list of (word, value) pairs, as returned by ``predict``, ``top`` and ``nearest``; it behaves as a list
    and only its repr is short: probabilities as percentages (``park 11.01%  store 3.49%``), other values to two
    decimals (``ran 0.61  hopped 0.59``)."""

    def __init__(self, pairs, percent):
        super().__init__(pairs)
        self.percent = percent

    def __repr__(self):
        if self.percent:
            return "  ".join(f"{w} {100 * v:.2f}%" for w, v in self)
        return "  ".join(f"{w} {v:.2f}" for w, v in self)


class Row(dict):
    """One earlier word's attention row (``Attention.row``): a dict whose repr rounds to three decimals."""

    def __repr__(self):
        return "{" + ", ".join(f"{k!r}: {round(v, 3) if isinstance(v, float) else v!r}" for k, v in self.items()) + "}"


@dataclass
class Context:
    """The words before the predicted one: ``words`` are the earlier words attention can read (the read's
    candidates), ``current`` the last word, ``distances`` each earlier word's distance from the current one (1 =
    the word just before it), ``positions`` their 1-based positions in the text."""
    words: list
    current: str
    distances: list
    positions: list


class Attention:
    """The engine's account of one position's attention (``Model.attention``): one row per earlier word."""

    def __init__(self, model, words, e):
        self.words = [model.word(t) for t in e["tokens"]]
        self.positions = [p + 1 for p in e["positions"]]
        self.distances = list(e["distances"])
        self.content, self.distance, self.by_query = e["content"], e["distance"], e["by_query"]
        self.scores, self.weights = e["scores"], e["weights"]
        self.read = e["read"]
        self.current = words[-1]
        self.entropy_bits, self.effective_reads = e["entropy_bits"], e["effective_reads"]

    def row(self, word_or_position):
        """One earlier word's row (a word means its last occurrence): position, distance, content, distance and
        by-query scores, score and weight."""
        i = _index(self.words, self.positions, word_or_position)
        return Row(word=self.words[i], position=self.positions[i], distance=self.distances[i],
                   content=float(self.content[i]), distance_score=float(self.distance[i]),
                   by_query=float(self.by_query[i]), score=float(self.scores[i]), weight=float(self.weights[i]))

    def __repr__(self):
        head = f"attention at {self.current!r}: {len(self.words)} earlier words, entropy {self.entropy_bits:.2f} bits"
        lines = [head, "  pos  word         content  distance  by_query    score   weight"]
        for i, w in enumerate(self.words):
            lines.append(f"  {self.positions[i]:>3}  {w:<11} {self.content[i]:+8.3f}  {self.distance[i]:+8.3f}  "
                         f"{self.by_query[i]:+8.3f}  {self.scores[i]:+7.3f}  {100 * self.weights[i]:5.1f}%")
        return "\n".join(lines)


def _index(words, positions, key):
    if isinstance(key, (int, np.integer)):
        if key not in positions:
            raise ValueError(f"position {key} is not an earlier word (earlier positions: 1..{len(positions)})")
        return positions.index(key)
    if key not in words:
        raise ValueError(f"{key!r} is not an earlier word")
    return len(words) - 1 - words[::-1].index(key)


class Model:
    """A saved model (verified when it is opened) with text in and words out."""

    def __init__(self, place):
        # ``engine`` is the base model alone. The parts above it run in a ``session``. The text layer
        # (``qlm.block.TextLayer``, "sentences/1") spells words outside the vocabulary when the model has a spell part.
        self.saved = _engine.SavedModel(place)
        self.engine, self.text = self.saved.base, self.saved.text
        self.place, self.id = place, self.saved.id
        self._composition = None
        self.vocab = self.text.vocab
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.END = self.engine.v

    # --- the model's capabilities
    @property
    def capabilities(self):
        """The model's library of acquired programs, a ``qlm.capabilities.Library`` whose every content id was verified
        when it was opened; None without one. The numeric read names its capabilities by these ids, and a composed
        session writes one Capability node per capability."""
        return self.saved.capabilities

    @property
    def capability_address(self):
        """The fitted address of the model's programs, a ``qlm.capabilities.CapabilityAddress``; None without one. It
        scores the library's Capability nodes (every capability it names is in ``capabilities``)."""
        return self.saved.capability_address

    # --- the whole composition
    @property
    def composition(self):
        """The model's composition (``qlm.block.Composition``: every part above the base, in its order), built on first
        use; None for a base model alone."""
        if self._composition is None and self.saved.stages:
            self._composition = self.saved.composition()
        return self._composition

    def session(self, max_tokens=4096, *, allowance=None):
        """A document over the model's whole composition (a ``qlm.session.Session``): ``push_text``, ``generate``,
        ``trace``. Numeric reads require the model's own Rust scorer and templates. Origins are recorded on the
        Token nodes: ``push_text`` is observed text, ``generate`` statistical.
        ``allowance`` is the step allowance, a dict of ``StepAllowance`` fields (``held_per_token`` and the rest); each
        field given replaces the standard one (3 and 2 nodes per token; 8 values per token, 4 per row value, 8 per
        width value). A larger one admits longer documents and changes nothing for a document the standard admits."""
        from .session import Session
        comp = self.composition
        if comp is None:
            raise ValueError("the model has no parts above its base; use model.engine's sessions")
        return Session(self, comp, max_tokens, allowance=allowance)

    def __repr__(self):
        parts = f", parts {'+'.join(self.saved.parts)}" if self.saved.parts else ""
        return f"qlm.Model({self.place!r}, id {self.id[:12]}…, arm {self.engine.arm}{parts})"

    # --- text and ids: the engine's text layer (``self.text``)
    def words(self, text):
        """The tokens of a text (a list of words is returned as it is)."""
        return self.text.tokens(text) if isinstance(text, str) else list(text)

    def ids(self, words):
        """Base ids of words or of a text's tokens (no spelling, no sentence ends): a word outside the vocabulary is
        ``<unk>`` (a model without ``<unk>`` refuses it)."""
        return self.text.ids(self.words(words))

    def word(self, i):
        return "END" if i == self.END else self.vocab[i]

    def encode(self, text):
        """Text to ids, END after each sentence. With a spell part the vocabulary is open: a word outside the
        vocabulary is spelled ([SPELL, c..., EOW]). Without one it is ``<unk>`` (a model without ``<unk>``
        refuses it)."""
        return self.text.encode(text)

    def decode(self, ids):
        """Ids (as ``encode`` gives them, or generated) to text: END a line break, spelled words reassembled."""
        return self.text.decode([int(t) for t in ids])

    # --- the engine's account of a prediction
    def _route(self, text, attend):
        if attend is None:
            return None
        ctx = self.context(text)
        i = _index(ctx.words, ctx.positions, attend)
        return [(ctx.positions[i] - 1, 1.0)]

    def attention(self, text, attend=None):
        """The engine's attention at the next-word position: an ``Attention`` table (one row per earlier word)."""
        words = self.words(text)
        return Attention(self, words, _engine.explain(self.engine, self.ids(words), self._route(words, attend)))

    def predict(self, text, top=5, read=True, attend=None):
        """The top next words with probabilities. ``read=False``: the read removed (r = 0). ``attend``: attention forced onto one earlier word (a 1-based position, or a word: its last
        occurrence), everything else unchanged."""
        words = self.words(text)
        e = _engine.explain(self.engine, self.ids(words), self._route(words, attend))
        p = _engine.softmax(e["logits"] if read else e["logits_without_read"])
        return self.top(p, k=top)

    def logit_parts(self, text, words, attend=None):
        """For each word, its next-word logit split by source: current word, read, bias (they sum to
        the logit). ``[p["read"] for p in model.logit_parts(text, ["lily", "tim"])]`` is what the read adds."""
        ws = self.words(text)
        parts = _engine.logit_parts(self.engine, self.ids(ws), self.ids(words), self._route(ws, attend))
        return [{"word": w, **p} for w, p in zip(self.words(words), parts)]

    # --- the steps, one call each
    def context(self, text):
        words = self.words(text)
        if len(words) < 2:
            raise ValueError("a context needs at least two words (earlier words and the current one)")
        n = len(words) - 1
        return Context(words[:-1], words[-1], [n - j for j in range(n)], list(range(1, n + 1)))

    def query(self, word):
        """The addressing vector of the current word."""
        return np.asarray(_engine.address_vectors(self.engine))[self.ids([word])[0]]

    def keys(self, words):
        """The addressing vectors of the earlier words, one row each."""
        return np.asarray(_engine.address_vectors(self.engine))[self.ids(words)]

    def content_scores(self, q, K):
        return _engine.content_scores(self.engine, np.ascontiguousarray(q, dtype=float), np.ascontiguousarray(K, dtype=float))

    def distance_scores(self, distances):
        return _engine.distance_scores(self.engine, list(distances))

    def query_distance_scores(self, q, distances):
        return _engine.query_distance_scores(self.engine, np.ascontiguousarray(q, dtype=float), list(distances))

    def attention_rule(self, scores):
        """The model's rule from scores to weights."""
        return _engine.weigh(self.engine, np.ascontiguousarray(scores, dtype=float))

    def values(self, words):
        """The value rows of words (what a read of each returns)."""
        return np.asarray(self.engine.value_table())[self.ids(words)]

    def read(self, words, weights):
        return _engine.read(self.engine, self.ids(words), np.ascontiguousarray(weights, dtype=float))

    def embed(self, word):
        """The input embedding of a word (the current word's block of the state)."""
        return _engine.embedding(self.engine, self.ids([word])[0])

    def state(self, current, read):
        """The readout's input: [embedding of the current word; read]."""
        return np.concatenate([self.embed(current), np.asarray(read)])

    def readout(self, state):
        """The next-word logits of a state."""
        return _engine.logits(self.engine, np.ascontiguousarray(state, dtype=float))

    def top(self, values, words=None, k=5):
        """The ``k`` largest entries: of a next-word distribution (``words`` omitted), or of values aligned with
        ``words`` (e.g. attention weights over ``ctx.words``)."""
        values = np.asarray(values)
        o = np.argsort(-values, kind="stable")[:k]
        percent = bool(values.ndim == 1 and np.all(values >= 0) and abs(values.sum() - 1) < 1e-9)
        if words is None:
            return Ranked([(self.word(int(i)), float(values[i])) for i in o], percent)
        return Ranked([(words[int(i)], float(values[i])) for i in o], percent)

    def nearest(self, vector, k=5):
        """The ``k`` words whose values are closest to ``vector`` by cosine."""
        return Ranked([(self.word(t), c) for t, c in _engine.nearest(self.engine, np.ascontiguousarray(vector, dtype=float), k)], False)
