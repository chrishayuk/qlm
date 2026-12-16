"""The working graph from Python (R-PY-1/2/3): a read-only copy of a session's graph, its mentions, the per-read
accounts, and typed interventions between pushes with the engine's refusals (names from qlm.observe: GRAPH_EDITS_KEY, GRAPH_EDIT_KEYS), each named in the record.

Part 1 needs only the published checkpoint bc (downloaded and verified into $QLM_HOME): a session without a numeric
read has no mentions and no reads, its graph copy is readable, every intervention is refused by name, and an unedited
record has no graph-edit key. Part 2 runs when QLM_NUMERIC_CK names a checkpoint with a numeric read: two
questions answered in one session give each answering read with its own operands; a value edit with the text held
constant changes the next distribution and is recorded; refusals are named; reading the accounts changes nothing.

    QLM_HOME=... [QLM_NUMERIC_CK=<checkpoint>] python python/tests/test_graph_view.py
"""
import os, shutil, sys, tempfile
import numpy as np
import qlm
from qlm import observe as E

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def refused(f, want, what):
    try:
        f()
    except ValueError as e:
        check(want in str(e), f"{what} ({e})")
        return
    check(False, f"{what} (not refused)")


def spell_composed(tmp):
    """bc with an open vocabulary composed onto it (as test_composed_load.py builds it): a composed session without a
    numeric read."""
    bc = qlm.load("bc")
    voc = qlm.SpellVocab(bc.engine.v + 1, bc.index["<unk>"], "abcdefghijklmnopqrstuvwxyz?", 26)
    ng = qlm.CharNgram.count([w for w in bc.vocab if w.isalpha()], 3, voc)
    spell = qlm.SpellSession(voc, ng, lam=0.5, half=2.0, beta=1.0, max_len=12)
    out = os.path.join(tmp, "composed")
    prov = {n: {"writer": "python/tests/test_graph_view.py", "sources": []} for n in ("spell", "composition")}
    qlm.write_sections(bc.path, out, "test", provenance=prov, composition=["spell"], spell=spell,
                       spell_text="sentences/1")
    return out


def part1():
    tmp = tempfile.mkdtemp()
    try:
        s = qlm.load(spell_composed(tmp)).session()
        s.push_text("the dog ran to the")
        part1_checks(s)
    finally:
        shutil.rmtree(tmp)


def part1_checks(s):
    check(s.mentions() == [] and s.reads() == [], "no numeric read: no mentions, no reads")
    check(len(s.graph().nodes_of("token")) > 0, "the graph copy holds the document's Tokens")
    tok = s.graph().nodes_of("token")[0]
    refused(lambda: s.set_mention_value(10 ** 9, 3), "no node", "a value edit of an unknown node")
    refused(lambda: s.set_mention_value(tok, 3), "not a mention", "a value edit of a Token")
    refused(lambda: s.repoint_mention(10 ** 9, tok), "no node", "a re-point of an unknown node")
    refused(lambda: s.repoint_mention(tok, tok), "not a mention", "a re-point of a Token")
    check(E.GRAPH_EDITS_KEY not in s.record(), "an unedited record has no graph edits")
    check(s.reads() == [] and s.mentions() == [], "the refusals changed nothing")


def part2(ck):
    m = qlm.load(ck, offline=True)

    def run(edit=None):
        s = m.session()
        s.push_text("What is seven minus two?")
        s.generate(1, stop_at_end=False)  # the line ends: the read at the next word start writes the mentions
        s.next_log_probs()
        if edit:
            edit(s)  # takes effect at the next read (a word start is read once)
        s.generate(3, stop_at_end=False)
        return s

    s = run()
    s.push_text(" plus three?")
    s.generate(4, stop_at_end=False)
    said = [r for r in s.reads() if r["said"]]
    check(len(said) >= 2, f"two answering reads are listed ({len(said)})")
    first = [x["node"] for x in s.mentions()[:2]]
    check(said[0]["operands"][:2] == first, "the first read's operands are its question's mentions")
    check(all(r["results"] and r["step"] > 0 for r in said), "each read lists the Results it wrote and its step")
    offered = lambda r: [n for n, _ in r["results"]] + r["operands"]
    check(all(e in offered(r) for r in said for e in r["said"][0]["expresses"]), "a saying expresses what its read offered")
    # an intervention, the text held constant
    a, b = run(), run(lambda s: s.set_mention_value(s.mentions()[0]["node"], 9))
    n_prompt = len(m.encode("What is seven minus two?"))
    check(a.ids[:n_prompt] == b.ids[:n_prompt], "the same prompt")
    check(not np.array_equal(a.next_log_probs(), b.next_log_probs()), "a value edit changes a later read's distribution")
    K = E.GRAPH_EDIT_KEYS
    rec = b.record().get(E.GRAPH_EDITS_KEY, [])
    check(len(rec) == 1 and rec[0][K["provenance"]] == E.GRAPH_EDIT_PROVENANCE and rec[0][K["new"]] == "9",
          "the edit is recorded")
    tok = b.mentions()[0]["token"]
    refused(lambda: b.set_mention_value(tok, 1), "not a mention", "a Token is not a mention")
    refused(lambda: b.repoint_mention(b.mentions()[0]["node"], tok), "not a Result", "a re-point to a Token")
    refused(lambda: b.set_mention_value(10 ** 9, 1), "no node", "an unknown node")
    # reading the accounts changes nothing
    c, d = run(), run()
    _ = (d.reads(), d.mentions(), d.graph())
    check(np.array_equal(c.next_log_probs(), d.next_log_probs()) and c.record() == d.record(),
          "reading the accounts changes nothing")


part1()
ck = os.environ.get("QLM_NUMERIC_CK")
if ck:
    part2(ck)
else:
    print("skip part 2: QLM_NUMERIC_CK not set")
print("PASS" if not FAILS else f"FAIL {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
