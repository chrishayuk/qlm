"""Parity of the engine's text layer "sentences/1" over a closed vocabulary (qlm-block ``spell::TextLayer``,
``qlm.Model.words/ids/encode/decode``) with an independent one in Python (``text_reference.py``) and, where it is at
hand, with the research code that one mirrors (q-lm-arch v6/engine_candidate.py ``CandidateBackend``, read from source).
The open layer is compared with the research code in Rust (qlm-block tests/open_text.rs).

Every comparison is exact: the same words, the same ids, byte-identical text, or both sides refusing. Compared:
- synthetic vocabularies (punctuation, ``<unk>`` inside a word, no ``<unk>``; a repeated word is refused);
- for each checkpoint given, its vocabulary (the engine's verified read against ``vocab.txt`` read by Python) and
  ``qlm.Model``'s text methods;
- words, encode, decode(encode) and ids on adversarial strings, on the bench smoke texts (the smoke samples' arguments
  in $QLM_BENCH_ARTIFACTS/smoke, if there) and, for a checkpoint, on TinyStories validation stories;
- decode of random id sequences, and of ids outside the vocabulary.

    HF_DATASETS_OFFLINE=1 .venv/bin/python python/tests/test_text_layer.py [CHECKPOINT ...]

Exits 1 on any mismatch.
"""
import ast
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qlm  # noqa: E402
from qlm.block import TextLayer  # noqa: E402
import text_reference as R  # noqa: E402

HOME = os.path.expanduser("~")
PARENT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ARCH = os.environ.get("QLM_ARCH", os.path.join(PARENT, "esoteric", "q-lm-arch"))
ARTIFACTS = os.environ.get("QLM_BENCH_ARTIFACTS", os.path.join(PARENT, "qlm-bench-artifacts"))
TS = os.path.join(HOME, ".cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots")
N_TS = int(os.environ.get("QLM_TEXT_TS", "3000"))

ADVERSARIAL = [
    "", " ", "\n\n\t  ", "Hello, World!", "\"Hi!\" she said. \"Bye.\" Then", 'He said "no." Then left.',
    "3.14 is pi. 1,000,000$ (approx) 50% off!", "e.g. a.b.c", "<unk> <UNK> <unk>x x<unk> <un k>", "<<unk>>",
    "Ünïcödé café naïve — “smart quotes” ‘x’ … done", "日本語のテキスト。終わり", "emoji 😀👍🏽 here!", "zero​width",
    "line para vt\x0bff\x0cfs\x1c", "İstanbul ß ﬁ ΣΑΣ", "a?! b... c?!\" d", "(((nested))) $$$ %%% ( x ) $ y",
    "' ' '' 's it's", "supercalifragilisticexpialidocious", "zzzqqqxxx", "abc123def456", "x" * 300,
    "\\ backslash / slash", "tab\tsep", "a\r\nb\rc", "END . END", "?", "!\"", ".\" a", "a .\" \" b", "?\"\"x",
    "\ud800 lone surrogate", "Lily's dog ran 22 miles!\"Wow\"", "  a  b12c ", "the <unk> ran.<UNK>",
    "Tom and Lily. They played", "...", ". . .", "a\n\nb", "\x00nul\x01", "ﬀ ǅ Ǆ ꞵ", "1.5x 2,000 3:30 4%",
]


class Report:
    def __init__(self):
        self.n, self.bad = 0, []

    def same(self, what, a, b):
        self.n += 1
        if a != b:
            self.bad.append((what, a, b))


def call(f, *a):
    try:
        return ("ok", f(*a))
    except (ValueError, IndexError, KeyError, TypeError, UnicodeError) as e:  # both sides refusing is parity
        return ("refused", type(e).__name__ if not isinstance(e, ValueError) else "ValueError")


def research_reference():
    """The research text layer's functions, read from q-lm-arch v6 source (the module imports research-only code)."""
    ec = os.path.join(ARCH, "v6/engine_candidate.py")
    if not os.path.exists(ec):
        return None
    ns = {"re": re}

    def take(path, consts, cls, methods):
        tree = ast.parse(open(path).read())
        body = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in consts for t in node.targets):
                body.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in consts:
                body.append(node)
            elif isinstance(node, ast.ClassDef) and node.name == cls:
                node.body = [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name in methods]
                node.bases, node.decorator_list = [], []
                body.append(node)
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)

    take(ec, {"TERMINAL", "NO_SPACE_BEFORE", "NO_SPACE_AFTER"}, "CandidateBackend", {"words", "encode", "decode"})
    return ns


class _Model:
    def __init__(self, vocab):
        self.vocab, self.END = vocab, len(vocab)
        self.index = {w: i for i, w in enumerate(vocab)}

    def word(self, i):
        return "END" if i == self.END else self.vocab[i]


def research_backend(ns, vocab):
    cb = object.__new__(ns["CandidateBackend"])
    cb.qlm, cb.model = qlm, _Model(vocab)
    cb.END, cb.unk = len(vocab), cb.model.index.get("<unk>")
    return cb


def smoke_texts():
    out, seen = [], set()
    files = sorted(glob.glob(os.path.join(ARTIFACTS, "smoke", "*nr7-em-native", "*.samples.jsonl")))
    if not files:
        files = sorted(glob.glob(os.path.join(ARTIFACTS, "smoke", "*", "*.samples.jsonl")))[:9]

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from strings(y)

    for f in files:
        for line in open(f, encoding="utf-8"):
            for s in strings(json.loads(line).get("arguments", [])):
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return out, files


def tinystories():
    # the comparison is part of the check: missing data or a missing reader fails the suite, never skips it
    files = sorted(glob.glob(os.path.join(TS, "*", "data", "validation-*.parquet")))
    if not files:
        sys.exit(f"FAIL: no TinyStories validation parquet under {TS} (the 3,000-text comparison cannot run)")
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("FAIL: pyarrow is missing (scripts/qualify/requirements.txt): the TinyStories comparison cannot run")
    texts = [t for t in pq.read_table(files[0], columns=["text"]).column("text").to_pylist()[:N_TS] if t is not None]
    if len(texts) < N_TS:
        sys.exit(f"FAIL: {len(texts)} TinyStories texts read, {N_TS} expected")
    return texts


def random_ids(rng, layer, n):
    return [[rng.randrange(0, layer.end + 1) for _ in range(rng.randrange(1, 40))] for _ in range(n)]


def compare_layer(rep, tag, eng, ref, texts, rng, research=None, model=None):
    ewords = lambda t: eng.words(t)  # noqa: E731
    for t in texts:
        w = call(ewords, t)
        rep.same(f"{tag} words {t[:60]!r}", w, call(ref.words, t))
        e = call(eng.encode, t)
        rep.same(f"{tag} encode {t[:60]!r}", e, call(ref.encode, t))
        if e[0] == "ok":
            rep.same(f"{tag} decode(encode) {t[:60]!r}", call(eng.decode, e[1]), call(ref.decode, e[1]))
        toks = call(eng.tokens, t)
        if toks[0] == "ok":
            rep.same(f"{tag} ids {t[:60]!r}", call(eng.ids, toks[1]), call(R.model_ids, eng.vocab, toks[1]))
        if model is not None:
            rep.same(f"{tag} Model.encode {t[:60]!r}", call(model.encode, t), e)
            if e[0] == "ok":
                rep.same(f"{tag} Model.decode {t[:60]!r}", call(model.decode, e[1]), call(ref.decode, e[1]))
            rep.same(f"{tag} Model.ids {t[:60]!r}", call(model.ids, t), call(R.model_ids, eng.vocab, t))
            rep.same(f"{tag} Model.words {t[:60]!r}", call(model.words, t), call(qlm.tokenize, t))
        if research is not None:
            rep.same(f"{tag} research words {t[:60]!r}", w, call(research.words, t))
            if research.unk is not None:
                rep.same(f"{tag} research encode {t[:60]!r}", e, call(research.encode, t))
                if e[0] == "ok":
                    rep.same(f"{tag} research decode {t[:60]!r}", call(eng.decode, e[1]), call(research.decode, e[1]))
    for ids in random_ids(rng, eng, 2000):
        d = call(eng.decode, ids)
        rep.same(f"{tag} decode {ids[:12]}", d, call(ref.decode, ids))
        if research is not None:
            rep.same(f"{tag} research decode {ids[:12]}", d, call(research.decode, ids))
    # refusals: ids past END and negative ids
    rep.same(f"{tag} decode [-1]", call(eng.decode, [-1])[0], "refused")
    rep.same(f"{tag} decode [END+1]", call(eng.decode, [eng.end + 1]), call(ref.decode, [eng.end + 1]))


def synthetic(rep, texts, rng, research):
    vocabs = {
        "punct+unk": ["the", "dog", "ran", ".", ",", "!", "?", "\"", "(", ")", "$", "%", "'", "s", "<unk>", ";", ":",
                      "-", "a", "1", "2"],
        "no-unk": ["the", "a", ".", "!", "\"", "dog"],
        "unk-inside": ["a<unk>b", "<unk>", "the", ".", "x"],
        "space-words": ["a b", " (", ") ", "\n", "<unk>", "."],
    }
    try:  # one form names one row, so a word given twice has no answer
        TextLayer(["the", "dog", "the"])
        rep.same("a repeated word", "accepted", "refused")
    except ValueError as e:
        rep.same("a repeated word", "duplicate" in str(e), True)
    for name, v in vocabs.items():
        eng = TextLayer(v)
        compare_layer(rep, f"[{name}]", eng, R.ClosedVocab(v), texts, rng,
                      research_backend(research, v) if research else None)


def main():
    rng = random.Random(20261208)
    research = research_reference()
    smoke, smoke_files = smoke_texts()
    ckpts = sys.argv[1:]
    ts = tinystories() if ckpts else []  # only a checkpoint is compared on them
    print(f"texts: {len(smoke)} bench smoke ({len(smoke_files)} files), {len(ts)} TinyStories, "
          f"{len(ADVERSARIAL)} adversarial; research reference {'read from ' + ARCH if research else 'absent'}")
    texts = smoke + ts + ADVERSARIAL
    total_n, total_bad = 0, []
    for path in ckpts:
        rep = Report()
        m = qlm.load(path)
        tag = f"[{os.path.basename(path)}]"
        rep.same(f"{tag} vocab", m.text.vocab, R.read_vocab(path))
        compare_layer(rep, tag, m.text, R.ClosedVocab(R.read_vocab(path)), texts, rng,
                      research_backend(research, m.vocab) if research else None, model=m)
        print(f"{tag}: {rep.n} compared, {len(rep.bad)} mismatches")
        total_n, total_bad = total_n + rep.n, total_bad + rep.bad
    rep = Report()
    synthetic(rep, smoke[:200] + ADVERSARIAL, rng, research)
    print(f"[synthetic vocabularies]: {rep.n} compared, {len(rep.bad)} mismatches")
    total_n, total_bad = total_n + rep.n, total_bad + rep.bad
    for what, a, b in total_bad[:20]:
        print(f"  MISMATCH {what}\n    engine:    {a!r}\n    reference: {b!r}")
    # the verdict in the qualification suite's form ("PASS n failures"), then the counts
    print(f"{'PASS' if not total_bad else 'FAIL'} {len(total_bad)} failures: {total_n} compared, {len(total_bad)} mismatches")
    return 1 if total_bad else 0


def test_text_layer_parity():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
