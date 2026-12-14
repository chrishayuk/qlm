"""``Session.ids`` is exactly what the engine's document holds, also after a push the engine refused part way.
No data: the engine's session is a stand-in that refuses beyond its limit."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from qlm.session import Session  # noqa: E402


class Engine:
    """Holds at most ``limit`` ids; greedy always says 7."""

    def __init__(self, limit):
        self.limit, self.held = limit, []

    def push_unscored(self, t, origin=None):
        if len(self.held) == self.limit:
            raise ValueError("limit")
        self.held.append(t)

    def greedy(self, n, stop=None):
        out = []
        for _ in range(n):
            self.push_unscored(7)
            out.append(7)
            if stop == 7:
                break
        return out

    def next_log_probs(self):
        return np.zeros(8)


class Model:
    END, engine = 7, None

    def encode(self, text):
        return [int(w) for w in text.split()]

    def decode(self, ids):
        return " ".join(map(str, ids))


class Composition:
    def __init__(self, limit):
        self.limit = limit

    def session(self, *a, **k):
        return Engine(self.limit)


def refused(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("not refused")


def session(limit):
    return Session(Model(), Composition(limit), limit, None)


s = session(3)
refused(lambda: s.push_text("1 2 3 4 5"))
assert s.ids == s._s.held == [1, 2, 3] and s.text == "1 2 3"
s = session(4)
s.push_text("1 2")
refused(lambda: s.generate(5, stop_at_end=False))
assert s.ids == s._s.held == [1, 2, 7, 7]
s = session(9)
s.push_text("1 2")
assert s.generate(5) == "7" and s.ids == s._s.held == [1, 2, 7]
assert s.generate(2, stop_at_end=False) == "7 7" and s.ids == s._s.held == [1, 2, 7, 7, 7]
assert s.generate(0) == "" and len(s.ids) == 5
# reached only after every assertion above held: the suite's verdict (scripts/qualify/run.py)
print("PASS 0 failures")
