"""The text layer of a checkpoint: text to ids and back. ``OpenVocab`` for a checkpoint with a spell section
(``config.spell``), ``ClosedVocab`` for any other (the same layer, with unknown words as ``<unk>``).

Text layer "sentences/1" (the one the research candidates were made with: q-lm-arch v6/engine_candidate.py's
``CandidateBackend.words/encode/decode`` under v6/openvocab.py's ``OVBackend.encode/decode``):

- **words:** the engine's ``tokenize``, with a sentence end (END) after ``.``, ``!`` or ``?`` when a word follows
  (not a closing quote), and after a closing quote that follows one of them when a word follows;
- **encode:** a word in the base vocabulary is its id; any other word is spelled, ``[SPELL, c1, ..., ck, EOW]``,
  over the section's alphabet (a character outside it is the fallback symbol); END is the base's END;
- **decode:** spelled words are reassembled (an unfinished one too); the base ids are joined with spaces, END as a
  line break, no space before ``.,!?;:%)'`` or after ``($``; each ``<unk>`` of the base text is replaced by its spelled
  word, unless the counts disagree.

Without a spell section (``ClosedVocab``), encode maps a word outside the vocabulary to ``<unk>`` (refused when the
vocabulary has none) and decode is the base decode above; for ids without spelled words the two layers agree.

Only the id-level pieces (the token extension and the spelling) are the engine's (``qlm.SpellVocab``).
"""
import re

from . import _engine

TEXT_LAYERS = ("sentences/1",)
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


class OpenVocab:
    """Encode and decode over a base vocabulary (``vocab``, ids 0..V-1; END = V) extended by a spell section."""

    def __init__(self, vocab, sections):
        cfg = sections.config("spell")
        if cfg["text"] not in TEXT_LAYERS:
            raise ValueError(f"spell section text layer {cfg['text']!r}: this package implements {TEXT_LAYERS}")
        self.vocab = vocab
        self.index = {w: i for i, w in enumerate(vocab)}
        self.END = len(vocab)
        self.spell_vocab = sections.spell_vocab()
        self.unk = int(cfg["unk"])
        if self.index.get("<unk>") != self.unk:
            raise ValueError(f"spell section unknown token {self.unk} is not the vocabulary's <unk>")
        self.alphabet = cfg["alphabet"]
        self.SPELL, self.EOW = self.spell_vocab.spell_id, self.spell_vocab.eow_id
        self.C0, self.n_vocab = self.spell_vocab.first_char_id, self.spell_vocab.n_vocab

    def words(self, text):
        return sentence_words(text)

    def encode(self, text):
        out = []
        for w in sentence_words(text):
            if w is None:
                out.append(self.END)
                continue
            i = self.index.get(w, self.unk)
            out.extend([i] if i != self.unk else self.spell_vocab.spell(w))
        return out

    def decode(self, ids):
        base, spelled, cur = [], [], None
        for t in ids:
            t = int(t)
            if t == self.SPELL:
                cur = []
            elif cur is not None and t == self.EOW:
                base.append(self.unk); spelled.append("".join(cur)); cur = None
            elif cur is not None and self.C0 <= t < self.n_vocab:
                cur.append(self.alphabet[t - self.C0])
            elif t <= self.END:
                if t == self.unk:
                    spelled.append(None)
                base.append(t)
        if cur:  # an unfinished spelled word
            base.append(self.unk); spelled.append("".join(cur))
        text = base_decode(self.vocab, base)
        parts = text.split("<unk>")
        if len(parts) != len(spelled) + 1:
            return text
        out = [parts[0]]
        for s, p in zip(spelled, parts[1:]):
            out.append("<unk>" if s is None else s); out.append(p)
        return "".join(out)
