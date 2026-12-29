"""Generates open_text.json: what the research code makes of texts over an open vocabulary, for qlm_block's
TextLayer. No part of the engine runs here.

The tokenizer is the regular expression of q-lm's tools/ts_prep.py over lowercased text, with the literal "<unk>" kept
whole. Words, encoding and decoding are q-lm-arch's: CandidateBackend (v6/engine_candidate.py) and OVBackend
(v6/openvocab.py), whose methods are read from their source, because the modules import research-only code.

Two differences are declared, and the generator marks both cases as refused: the research encoder writes "?" for a
character outside its alphabet, and its decoder drops an id that names nothing.

    QLM_ARCH=<q-lm-arch checkout> python3 open_text.py > open_text.json
"""
import ast
import hashlib
import json
import os
import random
import re

SEED = 20261229
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789?"
FALLBACK = 36
TOKEN = re.compile(r"<unk>|[a-z]+|[0-9]+|[^\sa-z0-9]")
VOCABULARIES = {
    "punctuation": ["the", "dog", "ran", ".", ",", "!", "?", "\"", "(", ")", "$", "%", "'", "s", "<unk>", ";", ":",
                    "-", "a", "1", "2"],
    "unknown inside a word": ["a<unk>b", "<unk>", "the", ".", "x"],
    "spaces inside words": ["a b", " (", ") ", "<unk>", "."],
}
TEXTS = [
    "", " ", "\n\n\t  ", "Hello, World!", "\"Hi!\" she said. \"Bye.\" Then", 'He said "no." Then left.',
    "3.14 is pi. 1,000,000$ (approx) 50% off!", "e.g. a.b.c", "<unk> <UNK> <unk>x x<unk> <un k>", "<<unk>>",
    "café naïve", "zorb 😀 here!", "a?! b... c?!\" d", "(((nested))) $$$ %%% ( x ) $ y", "' ' '' 's it's",
    "supercalifragilisticexpialidocious", "zzzqqqxxx", "abc123def456", "x" * 300, "tab\tsep", "a\r\nb\rc",
    "END . END", "?", "!\"", ".\" a", "a .\" \" b", "?\"\"x", "Lily's dog ran 22 miles!\"Wow\"", "  a  b12c ",
    "the <unk> ran.<UNK>", "Tom and Lily. They played", "...", ". . .", "a\n\nb", "1.5x 2,000 3:30 4%",
]
RANDOM_IDS = 150


def research():
    """The research code's names, and the sha256 of each file they were read from."""
    names, files = {"re": re}, {}

    def take(file, constants, cls, methods):
        path = os.path.join(os.environ["QLM_ARCH"], "v6", file)
        with open(path, "rb") as f:
            text = f.read()
        files["v6/" + file] = hashlib.sha256(text).hexdigest()
        body = []
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in constants for t in node.targets):
                body.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in constants:
                body.append(node)
            elif isinstance(node, ast.ClassDef) and node.name == cls:
                node.body = [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name in methods]
                node.bases, node.decorator_list = [], []
                body.append(node)
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), names)

    take("engine_candidate.py", {"TERMINAL", "NO_SPACE_BEFORE", "NO_SPACE_AFTER"}, "CandidateBackend",
         {"words", "decode"})
    take("openvocab.py", {"CHARS", "FALLBACK", "SYMS", "CIDX", "sym"}, "OVBackend",
         {"base_id", "spell", "encode", "decode"})
    assert names["SYMS"] == ALPHABET
    return names, files


class Tokenizer:
    @staticmethod
    def tokenize(text):
        return TOKEN.findall(text.lower())


class Base:
    def __init__(self, vocab):
        self.vocab, self.END = vocab, len(vocab)
        self.index = {w: i for i, w in enumerate(vocab)}

    def word(self, i):
        return self.vocab[i]


def backend(names, vocab):
    closed = object.__new__(names["CandidateBackend"])
    closed.qlm, closed.model, closed.END = Tokenizer, Base(vocab), len(vocab)
    closed.unk = closed.model.index["<unk>"]
    ov = object.__new__(names["OVBackend"])
    ov.inner, ov.inner_words = closed, closed.words
    ov.END, ov.unk, ov.base_index = closed.END, closed.unk, closed.model.index
    ov.V = ov.SPELL = closed.END + 1
    ov.EOW, ov.C0 = ov.V + 1, ov.V + 2
    ov.n_vocab = ov.C0 + len(ALPHABET)
    return ov


def random_ids(rng, ov):
    """Mostly spellings, whole and broken, among base words; now and then an id that names nothing."""
    kinds = [lambda: rng.randrange(ov.V), lambda: ov.SPELL, lambda: ov.EOW, lambda: rng.randrange(ov.C0, ov.n_vocab),
             lambda: rng.randrange(ov.C0, ov.n_vocab), lambda: ov.unk]
    ids = [rng.choice(kinds)() for _ in range(rng.randrange(1, 24))]
    if rng.random() < 0.1:
        ids[rng.randrange(len(ids))] = ov.n_vocab + rng.randrange(3)
    return ids


def main():
    (names, files), rng, out = research(), random.Random(SEED), []
    for name, vocab in VOCABULARIES.items():
        ov = backend(names, vocab)

        def decoded(ids):
            return None if max(ids, default=0) >= ov.n_vocab else ov.decode(ids)

        texts = []
        for text in TEXTS:
            words = ov.inner_words(text)
            spelled = [w for w in words if w is not None and ov.base_index.get(w, ov.unk) == ov.unk]
            ids = ov.encode(text) if all(c in ALPHABET for w in spelled for c in w) else None
            texts.append({"text": text, "words": words, "ids": ids, "back": None if ids is None else decoded(ids)})
        ids = [random_ids(rng, ov) for _ in range(RANDOM_IDS)]
        out.append({"name": name, "vocab": vocab, "unk": ov.unk, "texts": texts,
                    "ids": [{"ids": i, "text": decoded(i)} for i in ids]})
    print(json.dumps({"source": "q-lm-arch v6 CandidateBackend and OVBackend, q-lm tools/ts_prep.py's tokenizer",
                      "files": files, "seed": SEED, "alphabet": ALPHABET, "fallback": FALLBACK, "vocabularies": out}))


if __name__ == "__main__":
    main()
