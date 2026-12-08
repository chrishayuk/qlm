"""The research selector of q-lm-arch v6/numop.py as an engine selection policy (qlm.transitional.derive).

The engine enumerates and executes the derivations; this adapter scores them with numop's own
features and its unchanged scorer Doc.score (θ·φ + Σ W·svec). It is research-layer code: the
features (operation and word conjunctions, word classes, units, the question entity) stay here.

Depth 0 and 1 features are numop's own (Doc.candidates); a depth-k item's features are those of
numop's Doc.extend for the same structure (the item it extends, the operation, the record and the
order), built with numop's helper functions as in its frozen revision (fec6c71).

As a registered policy (``register()``; name NAME): a checkpoint's read_policy section holds its parameters (θ, W, and
the word classes and embedding its features read) and DESCRIPTION; ``factory`` builds the scorer from them. What stays
here, research-side: the feature extraction (numop.parse, numop.Doc: tokens, records, units, subjects, the feature
templates and their hashing) and this adapter. Everything numeric it reads comes from the checkpoint.
"""
import hashlib
import itertools
import os
import sys

# numop.py at its frozen revision fec6c71: the sha256 nr7-em.FROZEN.sha256 records for v6/numop.py (checked by register())
NUMOP_SHA256 = "49ddedab9bd435b71a82d6ac919b39267ce70ad22a5013f84b0b3238d4617630"


def _arch():
    """The q-lm-arch checkout, from QLM_ARCH (required: engine code does not default to a research worktree)."""
    a = os.environ.get("QLM_ARCH")
    if not a:
        raise RuntimeError("QLM_ARCH is not set: set it to the q-lm-arch checkout that holds v6/numop.py "
                           "(make passes ARCH=...; the qualify harness passes its QLM_ARCH)")
    return os.path.abspath(os.path.expanduser(a))


def _numop():
    """numop (q-lm-arch v6/numop.py): the one already imported, else loaded from its file alone (no directory of the
    research layer is listed or put on the path)."""
    if "numop" in sys.modules:
        return sys.modules["numop"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("numop", os.path.join(_arch(), "v6", "numop.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["numop"] = m
    spec.loader.exec_module(m)
    return m


numop = _numop()

SYM = {"ADD": "+", "SUB": "-", "MUL": "*", "DIV": "/"}


def numop_policy(doc, theta, W):
    """A callable policy(level, items) -> scores for qlm.transitional.derive over the records of `doc`."""
    R = doc.recs
    c0, d1 = doc.candidates()
    by_pair, j = {}, 0
    for i, k in itertools.permutations(range(len(R)), 2):  # numop's own d1 order (division by zero skipped)
        for op in numop.OPS:
            if numop.apply(op, R[i]["v"], R[k]["v"]) is None:
                continue
            by_pair[i, k, op] = d1[j]
            j += 1
    store = []  # per derivation index: (features, dense keys, used records, last sentence)

    def policy(level, items):
        out = []
        for op, operands, _text, v, _used, _last in items:
            if level == 0:
                _, f, dk = c0[operands[0][1]]
                store.append((f, dk, {operands[0][1]}, R[operands[0][1]]["s"]))
            elif level == 1:
                _, f, dk, used, s1 = by_pair[operands[0][1], operands[1][1], SYM[op]]
                store.append((f, dk, used, s1))
            else:
                first = operands[0][0] == "d"
                pj, k = (operands[0][1], operands[1][1]) if first else (operands[1][1], operands[0][1])
                f1, dk1, used, s1 = store[pj]
                c, o = R[k], SYM[op]
                role = "b" if first else "a"
                f = (f1 + [numop._h("d%d" % level), numop._h("ord2", o, first, k > max(used))] + doc.op_feats(o, role, c["s"])
                     + doc.rec_feats(o, role, c) + [numop._h("chain", o, s1 <= c["s"])]
                     + numop.vfeats(v, level, len(R) - len(used) - 1, len(doc.sents) > 1))
                dk = dk1 + [(numop.BLOCK[o, role], c["s"])]
                store.append((f, dk, used | {k}, max(s1, c["s"])))
            out.append(doc.score(theta, W, store[-1][0], store[-1][1]))
        return out

    return policy


# --- the policy as checkpoint data (a read_policy section) and its registration by name

NAME = "numop/fec6c71"  # numop.py at its frozen revision (nr7-em.FROZEN.sha256)

DESCRIPTION = {
    "policy": "q-lm-arch v6/numop.py (frozen revision fec6c71): score(derivation) = sum(theta[phi]) + "
              "sum over dense keys (b, s) of w[b] . svec(s); P(derivation) = softmax over a read's derivations",
    "adapter": "qlm python/research/numop_policy.py: numop_policy(Doc(frame_text), theta, w)",
    "params": {
        "theta": "hashed feature weights, 2^20 (crc32 of the feature's repr mod 2^20)",
        "w": "dense weights per (operation, role) block: 12 blocks (+ - * /) x (a b q) of 64",
        "word_classes": "class of each checkpoint vocabulary word (k-means, 64 classes; runs/explore/arch031-classes-k64.npy)",
        "word_embedding": "SVD-64 corpus embedding row of each checkpoint vocabulary word (data/ts/embed-100000-svd-64.npz), "
                          "rows normalised by the policy",
    },
    "vocabulary": "word ids are the checkpoint vocabulary's (runs/explore/arch039-vocab.json equals it, checked when written)",
    "feature_templates": {
        "depth 0 (a record)": ["d0", "d0inq: record in the question sentence", "d0ent: sentence subject = question entity",
                               "d0unit: unit = question unit", "d0word: written as a word",
                               "d0q x content word of the question, and its class", "value features"],
        "depth 1 (record op record)": ["d1", "ord: op x operand order", "same: op x same sentence",
                                       "sament: op x same sentence subject",
                                       "o{op}{role} x content word of the operand's sentence (not a shared unit), and its class",
                                       "q{op} x content word of the question, and its class (role a)", "op",
                                       "record features per role: ent, inq, unit, word, last sentence", "value features"],
        "depth k >= 2 (derivation op record)": ["d{k}", "ord2: op x order x record after the used ones",
                                                "operand sentence and question words as at depth 1",
                                                "record features", "chain: op x sentence order", "value features"],
        "value features": ["int: level x integer", "neg: level x negative x story", "unused: level x min(unused records, 4)"],
        "dense keys": ["(op, role) block x mean normalised embedding of the operand sentence's content words "
                       "(question words for role q), shared units removed"],
        "words": "lower-cased TOK tokens; content words: alphabetic, not in numop.FUNC; units: the counted things "
                 "(numop.parse, numop.qunit)",
    },
}


def params(model_path, vocab):
    """The policy's parameters for the checkpoint (θ and W of `model_path` as numop.load_model reads them; the word
    classes and embedding numop's features read), checked against the checkpoint vocabulary `vocab`."""
    import numpy as np
    v, cls = numop._classes()
    if v != {w: i for i, w in enumerate(vocab[:len(v)])} or len(cls) != len(v):
        raise ValueError("numop's vocabulary is not the checkpoint vocabulary in id order")
    theta, W = numop.load_model(model_path)
    import os
    X = np.load(os.path.join(numop.ROOT, "data/ts/embed-100000-svd-64.npz"))["matrix"]
    if X.shape[0] != len(v):
        raise ValueError(f"embedding rows {X.shape[0]} for {len(v)} words")
    return {"theta": theta, "w": W, "word_classes": cls.astype(np.float64), "word_embedding": X.astype(np.float64)}


def factory(params, description, vocab):
    """The registered policy: numop's scorer with the checkpoint's parameters. numop's word tables are set from them, so
    numop reads no file."""
    import numpy as np
    cls = params["word_classes"]
    if not np.array_equal(cls, np.round(cls)):
        raise ValueError("word classes must be integers")
    numop._VOCAB = {w: i for i, w in enumerate(vocab[:len(cls)])}
    numop._CLS = cls.astype(np.int64)
    X = np.asarray(params["word_embedding"], np.float64)  # as numop.wemb: float32 rows, normalised in float64
    numop._EMB = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    theta, W = np.asarray(params["theta"], np.float64), np.asarray(params["w"], np.float64)
    return lambda text: numop_policy(numop.Doc(text), theta, W)


def numop_sha256():
    """sha256 of the numop.py this module runs (the file it was loaded from)."""
    with open(numop.__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def register():
    """Register this policy with qlm under NAME, after checking that the numop.py it runs is the frozen revision NAME
    names (NUMOP_SHA256): a policy registered under a frozen name must run that code."""
    got = numop_sha256()
    if got != NUMOP_SHA256:
        raise RuntimeError(f"{numop.__file__} has sha256 {got}, not {NUMOP_SHA256} ({NAME}, nr7-em.FROZEN.sha256); "
                           f"the policy {NAME} is not registered over different code")
    from qlm.transitional import register_read_policy
    register_read_policy(NAME, factory)
