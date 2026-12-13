"""Shared conformance cases for refused slot commits (engine and VINDEX), written independently of the Rust code.
The store: key -> {slot class -> (value, time)}; a commit ticks the clock and writes every value token of the span
(except the subject) into the subject's slot slot_of[value], later tokens overwriting earlier ones of the same slot,
then writes the subject into slot slot_of[subject] of each addressable value. A refused commit changes nothing.
Engine budgets: max_nodes = distinct tokens held as keys or values; max_edges = slots per key.
Usage: python3 make_cases.py > cases.jsonl"""
import json, sys

def writes(cfg, subject, span):
    w = [(subject, cfg["slot_of"][t], t) for t in span if t != subject and cfg["value"][t]]
    back = cfg["slot_of"][subject]
    return w + [(t, back, subject) for (_, _, t) in list(w) if cfg["addressable"][t]]

class Store:
    def __init__(self): self.e, self.clock, self.nodes = {}, 0, set()
    def fits(self, ws, b):
        new = {t for k, _, v in ws for t in (k, v)} - self.nodes
        if len(self.nodes) + len(new) > b["max_nodes"]: return False
        need = {}
        for k, c, _ in ws: need.setdefault(k, set()).add(c)
        return all(len(set(self.e.get(k, {})) | cs) <= b["max_edges"] for k, cs in need.items())
    def commit(self, cfg, subject, span, b):
        ws = writes(cfg, subject, span)
        if not self.fits(ws, b): return False
        self.clock += 1
        for k, c, v in ws:
            self.e.setdefault(k, {})[c] = (v, self.clock); self.nodes |= {k, v}
        return True
    def dump(self):
        return {"clock": self.clock, "entries": [[k, [[c, v, t] for c, (v, t) in sorted(s.items())]] for k, s in sorted(self.e.items()) if s]}

n = 12
cfg = {"slot_of": [t % 3 for t in range(n)], "value": [1] * n, "addressable": [1 if t < 4 else 0 for t in range(n)]}
free = {"max_nodes": 10 ** 6, "max_edges": 10 ** 6}
first = [{"subject": 0, "span": [4, 5]}, {"subject": 1, "span": [6, 2]}]
refused = {"subject": 0, "span": [7, 2, 9, 3]}   # new nodes 7, 9, 3 (2 exists); writes to subject 0, then back-links from 2 and 3
nxt = {"subject": 0, "span": [4]}

def base(b):
    s = Store()
    for c in first: assert s.commit(cfg, c["subject"], c["span"], b)
    return s

held = len(base(free).nodes)                      # nodes before the refused commit
ws = writes(cfg, refused["subject"], refused["span"])
cases = []
# by node budget: the unchecked store would run out at the first, a middle, and the last write that needs a new node
for name, extra in (("nodes_first_write", 0), ("nodes_middle_write", 1), ("nodes_last_write", 2)):
    cases.append((name, {"max_nodes": held + extra, "max_edges": 10 ** 6}))
# by edge budget: subject 0 holds slots 1 and 2 and the span needs slot 0 as well
cases.append(("edges_subject", {"max_nodes": 10 ** 6, "max_edges": 2}))
for name, b in cases:
    s = base(b); before = s.dump()
    assert not s.commit(cfg, refused["subject"], refused["span"], b), name
    after = s.dump(); assert json.dumps(before) == json.dumps(after)
    assert s.commit(cfg, nxt["subject"], nxt["span"], b), name
    an = s.dump(); assert an["clock"] == before["clock"] + 1
    print(json.dumps({"case": name, "config": cfg, "budget": b, "commits": first, "refused": refused, "before": before, "after": after, "next": nxt, "after_next": an}, separators=(",", ":")))
# control: the same commit with room succeeds
s = base(free); before = s.dump(); assert s.commit(cfg, refused["subject"], refused["span"], free)
print(json.dumps({"case": "control_fits", "config": cfg, "budget": free, "commits": first + [refused], "refused": None, "before": before, "after": s.dump(), "next": nxt, "after_next": (s.commit(cfg, 0, [4], free), s.dump())[1]}, separators=(",", ":")))
