"""Graph edits on the delivered checkpoint, through the session the CLI runs: DEL4-base-1 (08a5777f) migrated offline
to a declared slot version budget (slot_rules.max_versions = 16; checkpoint 5fd7b229, qlm-archive
delivery-2026-12-12/del3/b2y-mv16) and then to a declared identity policy (slot_rules.identity: one Entity per word;
checkpoint e5a7de30, del3/b2y-mv16-id) and its per-read identity assignment limit (identity.max_assignments = 1;
checkpoint df079e6c, del3/b2y-mv16-s2b), arrays unchanged, each with its DERIVED.txt (chain: del3/REDECLARATIONS.md).
The frozen 08a5777f is refused by the engine (MISSING_MAX_VERSIONS), mv16 (MISSING_IDENTITY) and mv16-id too.

Runs when QLM_DEL4_CK names that checkpoint (the gate sets it); without it, it says so and passes.

1. Read, edit a slot, read again: the second read is the edited graph's, every bit equal to a session edited before
   its first read; a self-write after a read gives back every bit.
2. On question-framed text AND on plain narrative: a read holds the mentions it read until its offer expires, and the
   read of the current word start holds every mention until the next word. Editing a
   held mention (its value, or a re-point) raises qlm.observe.HeldByOpenRead (a ValueError carrying mention, goal and
   token), and the distribution, mentions, reads and record are unchanged. Generation goes on; once the read no
   longer holds the mention the same edit is accepted.

    QLM_HOME=... QLM_DEL4_CK=<checkpoint> python python/tests/test_del4_base_edits.py
"""
import json
import os
import sys

import numpy as np

import qlm
from qlm import observe as E

# DEL4-base-1 (08a5777f) with slot_rules.max_versions = 16 (the smallest measured budget the gate never exhausts) and
# slot_rules.identity = one Entity per word (lexical 1, introduced 1, introduced_beside 0, max_candidates 1,
# max_assignments 1)
DEL4_BASE_MV16_S2B = "df079e6c60596b4e6053b180285cca97feef9ff7f00869bed05fe85f84079618"
HELD = E.GRAPH_EDIT_HELD_BY_OPEN_READ
SLOT_FACTS = "lily has a red ball . the ball is"
SLOT_VALUES = ["blue", "green", "big", "yellow", "small", "pink"]
QA = ("Question: Tom has 2 cats and 5 dogs. How many pets does Tom have?\nAnswer: 7\n\n"
      "Question: Lily has 3 apples. Tom gives her 4 apples. How many apples does Lily have?\nAnswer:")
NARRATIVE = "Lily has 3 apples. Tom gives Lily 4 apples. Now Lily has"


def bits(p):
    return np.asarray(p, dtype=np.float64).view(np.uint64).tolist()


def check(ok, what):
    if not ok:
        raise AssertionError(what)
    print("ok:", what)


def slot_edits(m):
    def facts():
        s = m.session()
        s.push_text(SLOT_FACTS)
        return s

    state = facts().slot_state()
    check(bool(state), "the facts write slots")
    key = next(iter(state))
    cls, (held, _) = next(iter(state[key].items()))
    new = None
    for w in SLOT_VALUES:
        try:
            facts().apply_graph_edit(E.SlotSet(key, cls, m.index[w]))
        except ValueError:
            continue
        new = m.index[w]
        break
    check(new is not None, "a replacement value is accepted")
    before = facts()
    unedited = bits(before.next_log_probs())
    edited_first = facts()
    edited_first.apply_graph_edit(E.SlotSet(key, cls, new))
    want = bits(edited_first.next_log_probs())
    check(want != unedited, "the slot edit changes the read")
    s = facts()
    check(bits(s.next_log_probs()) == unedited, "the first read is the unedited one")
    s.apply_graph_edit(E.SlotSet(key, cls, new))
    check(bits(s.next_log_probs()) == want, "read, edit, read: the second read is the edited graph's")
    same = facts()
    first = bits(same.next_log_probs())
    same.apply_graph_edit(E.SlotSet(key, cls, held))
    check(bits(same.next_log_probs()) == first, "a self-write after a read is bit-identical")
    check(len(same.record().get("interventions", [])) == 1, "and recorded")


def state(s):
    return (bits(s.next_log_probs()), json.dumps(s.mentions(), default=str), json.dumps(s.reads(), default=str),
            json.dumps(s.record(), default=str, sort_keys=True))


def open_read(m, text):
    """A session of the longest word prefix of `text` at whose end a read opens (the read made by next_log_probs there,
    so it holds its records until its offer expires), and that prefix; None if no prefix opens one."""
    words = text.split(" ")
    for k in range(len(words), 0, -1):
        s = m.session()
        s.push_text(" ".join(words[:k]))
        closed = len(s.reads())
        s.next_log_probs()
        if len(s.reads()) > closed:
            return s, " ".join(words[:k])
    return None, None


def held_mentions(m, text, what):
    s, prefix = open_read(m, text)
    check(s is not None, f"{what}: base-1 opens a numeric read (at the end of {prefix!r})")
    reads = s.reads()
    mentions = {x["node"] for x in s.mentions()}
    held = [o for o in reads[-1]["operands"] if o in mentions]
    check(bool(held), f"{what}: the open read holds mentions {held}")
    n = held[0]
    # ids are StampedNodes of this session's one epoch (no reconstruction here): ordered by their node number
    earlier = sorted((c for r in reads[:-1] for c in r["held"] if c not in mentions and c.node < n.node),
                     key=lambda c: c.node)
    before = state(s)
    edits = [("value", lambda: s.apply_graph_edit(E.MentionValue(n, 40)))]
    check(bool(earlier) or what != "question-framed", f"{what}: an earlier held Result to re-point to")
    if earlier:
        edits.append(("re-point", lambda: s.apply_graph_edit(E.MentionRepoint(n, earlier[-1]))))
    for kind, edit in edits:
        try:
            edit()
            raise AssertionError(f"{what}: the {kind} edit of a held mention was accepted")
        except E.HeldByOpenRead as e:
            check(HELD in str(e) and e.mention == n and (e.goal is not None or e.token is not None),
                  f"{what}: the {kind} edit is refused, typed (mention {e.mention}, goal {e.goal}, token {e.token})")
    check(state(s) == before, f"{what}: the refused edits change nothing (distribution, mentions, reads, record)")
    s.generate(3, stop_at_end=False)
    check(True, f"{what}: generation goes on")
    s.apply_graph_edit(E.MentionValue(n, 40))
    check(len(s.record()["interventions"]) == 1, f"{what}: once the read no longer holds it (after the next words) the same edit is accepted")
    s.generate(2, stop_at_end=False)


def main():
    ck = os.environ.get("QLM_DEL4_CK")
    if not ck:
        print("skip: QLM_DEL4_CK not set")
        return 0
    m = qlm.load(ck, offline=True)
    check(m.id == DEL4_BASE_MV16_S2B,
          f"the checkpoint is DEL4-base-1 with a declared version budget and identity policy ({DEL4_BASE_MV16_S2B[:8]})")
    ids = list(m.session().push_text("Question: Lily has 3 apples and 4 pears. How many fruits?\nAnswer: 7"))
    args = (ids, 1, True, "all")
    plain = m.session()._s.invoke_rows(*args)
    rows = m.session()._s.invoke_rows(*args, evidence=(len(plain), 10000))
    dense = 0
    for row in rows:
        for name in ("value", "boolean"):
            read = row[name]
            if read is None:
                continue
            terms = read.pop("terms")
            if isinstance(terms, dict):
                assert terms["none"] in ("boolean", "across_sign", "no_goal")
                continue
            assert len(terms) == read["count"]
            vectors = read.pop("vectors")
            sources = {v["sentence"] for v in vectors if v["vector"]}
            assert len(sources) == len(vectors)
            for candidate in terms:
                for term in candidate["terms"]:
                    if "dense" in term:
                        assert term["sentence"] in sources
                        dense += 1
    check(dense > 0 and rows == plain, "numeric evidence resolves vectors and preserves ordinary rows")
    slot_edits(m)
    held_mentions(m, QA, "question-framed")
    held_mentions(m, NARRATIVE, "plain narrative")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
