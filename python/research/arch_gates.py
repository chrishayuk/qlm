"""Research-layer loaders: the research gate tables of q-lm-arch v6/numread.py (arch043-gate.pkl) and
v6/boolread.py (arch044-bool.pkl) as qlm.transitional.CountedGate, and the research keys as word lists.

The research keys are tuples (w-2, w-1, question type); the question type is a tuple of words
(the first two of the latest question; the Boolean read keeps the first) or None. As engine keys:
[w-2, w-1] + the question-type words, with None (no question) as one None per question-type
component; a shorter question type is padded by the table. Words are interned in the table's word
pool, which starts with the base vocabulary in id order.
"""
from qlm.transitional import CountedGate


def num_key(k):
    """The operation read's key: width 4."""
    return [k[0], k[1]] + ([None, None] if k[2] is None else list(k[2]))


def bool_key(k):
    """The Boolean read's key (question type cut to one word; an empty one counts as none): width 3."""
    return [k[0], k[1]] + ([None] if not k[2] else list(k[2][:1]))


def load_gate(stats, key, width, vocab, a, b, min_lam):
    """The research counts {key: n}, {key: hits} as a CountedGate (s = 2, coarse key = the last two words)."""
    entries = [(key(k), int(n), int(stats["hit"].get(k, 0))) for k, n in stats["n"].items()]
    return CountedGate(vocab, entries, a=a, b=b, s=2.0, width=width, coarse_len=2, min_lam=min_lam)
