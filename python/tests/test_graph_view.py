"""The working graph from Python (R-PY-1/2/3/4): a read-only copy of a session's graph, its mentions, the per-read
accounts, and typed interventions between pushes with the engine's refusals (names from qlm.observe: GRAPH_EDITS_KEY, GRAPH_EDIT_KEYS), each named in the record.

Parts 1, 4 and 6 run on the small native model the Rust CLI fits for the test (native_fixture.fitted), which needs
no published checkpoint: under the exact memory composed in that checkpoint. (A format 3 checkpoint holds no slot read and no open
vocabulary, so edits of slots and the spelled-word stand-in's refusal are the Rust tests'.) Part 1: a session
without a numeric read has no mentions and no reads, its graph copy is readable, every intervention is refused by name,
and an unedited record has no graph-edit key; a refused push leaves the session usable (`broken` is False). Part 4 edits
a completed sentence's Token through apply_graph_edit: typed refusals change nothing, an accepted edit is recorded and
marked, and the story's stores are indexes of the Token nodes before and after it (story_diagnostics). Part 6: a
control edge changes no later log-probability. Part 2 runs when QLM_NUMERIC_CK names a checkpoint with a numeric read:
two questions answered in one session give each answering read with its own operands; a value edit with the text held
constant changes the next distribution and is recorded; refusals are named; reading the accounts changes nothing.
Part 5 runs when QLM_BASE_CK names a delivered checkpoint.

    [QLM_NUMERIC_CK=<checkpoint>] [QLM_BASE_CK=<checkpoint>] python python/tests/test_graph_view.py
"""
import os
import shutil
import sys
import tempfile
import numpy as np
import qlm
from qlm import observe as E
from native_fixture import fitted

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


def native_composed(tmp):
    """The small native model the Rust CLI fits, with an exact memory composed onto it (native_fixture.fitted): a
    composed session without a numeric read. The model and a new session."""
    m = qlm.load(fitted(tmp))
    return m, m.session


def part1(make):
    tmp = tempfile.mkdtemp()
    try:
        _, new = make(tmp)
        s = new()
        s.push_text("the dog ran to the")
        part1_checks(s)
        # an intervention is not a token origin: a push with it is refused and changes nothing (N9)
        ids = list(s.ids)
        try:
            s.push(ids[-1], "intervention")
            check(False, "a push with origin intervention is refused")
        except ValueError as e:
            check("not a token origin" in str(e) and s.ids == ids, "a push with origin intervention is refused")
        check(not s.broken and s._s.broken is False, "a refused push is rolled back: the session is not broken")
        s.push(ids[-1], "observed")
        check(not s.broken, "the session goes on after a refusal")
    finally:
        shutil.rmtree(tmp)


def part1_checks(s):
    check(s.mentions() == [] and s.reads() == [], "no numeric read: no mentions, no reads")
    check(len(s.graph().nodes_of("token")) > 0, "the graph copy holds the document's Tokens")
    tok = s.graph().nodes_of("token")[0]
    refused(lambda: s.apply_graph_edit(E.MentionValue(10 ** 9, 3)), "no node", "a value edit of an unknown node")
    refused(lambda: s.apply_graph_edit(E.MentionValue(tok, 3)), "not a mention", "a value edit of a Token")
    refused(lambda: s.apply_graph_edit(E.MentionRepoint(10 ** 9, tok)), "no node", "a re-point of an unknown node")
    refused(lambda: s.apply_graph_edit(E.MentionRepoint(tok, tok)), "not a mention", "a re-point of a Token")
    # the mention and slot edits raise what their own methods raised before they moved onto apply_graph_edit: exactly a
    # ValueError (a held mention's is HeldByOpenRead, part 2 and test_del4_base_edits.py)
    for edit, want in ((E.MentionValue(10 ** 9, 3), "no node"), (E.MentionRepoint(tok, tok), "not a mention"),
                       (E.SlotSet(1, 0, 3), "no slot read"), (E.SlotMove(1, 0, 2), "no slot read"),
                       (E.SlotClear(1, 0), "no slot read")):
        try:
            s.apply_graph_edit(edit)
            check(False, f"{edit!r} is refused")
        except ValueError as e:
            check(type(e) is ValueError and want in str(e), f"{edit!r} raises a ValueError ({type(e).__name__}: {e})")
    check(E.MentionValue(3, 2).value == 2 and E.MentionRepoint(3, 1).to == 1 and E.SlotMove(1, 2, 3).to_key == 3
          and E.SlotSet(1, 2, 3) == E.SlotSet(1, 2, 3) and E.SlotClear(1, 2).slot_class == 2, "the requests' fields")
    check(E.GRAPH_EDITS_KEY not in s.record(), "an unedited record has no graph edits")
    check(s.reads() == [] and s.mentions() == [], "the refusals changed nothing")


def part2(ck):
    m = qlm.load(ck, offline=True)
    V = E.GRAPH_VIEW_KEYS

    question = "What is seven minus two?"
    # Greedy text can continue the story instead of opening an answer.
    # Preserve that trajectory as a control, including the reads it made.
    def free_text():
        s = m.session()
        s.push_text(question)
        s.generate(1, stop_at_end=False)
        s.next_log_probs()
        s.generate(3, stop_at_end=False)
        s.push_text(" plus three?")
        s.generate(4, stop_at_end=False)
        return s.ids, s.reads()

    check(free_text() == free_text(), "the unconstrained continuation and reads replay exactly")

    def offer():
        s = m.session()
        s.push_text(question)
        s.push(m.END, "observed")
        s.push_text("Answer :")
        s.next_log_probs()
        if not s.mentions():
            raise AssertionError("the completed question did not write its mentions")
        return s

    def run(edit=None):
        s = offer()
        # Close the active offer before editing. Read again at the same
        # cue in both forks without supplying an answer or new quantities.
        s.push(m.END, "observed")
        if edit:
            edit(s)
        s.push_text("Answer :")
        return s

    s = offer()
    s.generate(1, stop_at_end=False)
    s.push(m.END, "observed")
    s.push_text(" plus three?")
    s.push(m.END, "observed")
    s.push_text("Answer :")
    s.generate(4, stop_at_end=True)  # an answer can require SPELL, digits and EOW
    said = [r for r in s.reads() if r[V["said"]]]
    check(len(said) >= 2, f"two answering reads are listed ({len(said)})")
    if len(said) < 2:
        return  # check recorded a failure, avoid indexing a missing read
    first = [x[V["node"]] for x in s.mentions()[:2]]
    check(said[0][V["operands"]][:2] == first, "the first read's operands are its question's mentions")
    check(all(r[V["results"]] and r[V["step"]] > 0 for r in said), "each read lists the Results it wrote and its step")
    def offered(r):
        return [n for n, _ in r[V["results"]]] + r[V["operands"]]
    check(all(e in offered(r) for r in said for e in r[V["said"]][0][V["expresses"]]), "a saying expresses what its read offered")
    # an intervention, the text held constant
    a, b = run(), run(lambda s: s.apply_graph_edit(E.MentionValue(s.mentions()[0][V["node"]], 9)))
    check(a.ids == b.ids, "the same complete prompt including the answer cue")
    check(not np.array_equal(a.next_log_probs(), b.next_log_probs()), "a value edit changes a later read's distribution")
    def restore(s):
        node = s.mentions()[0][V["node"]]
        s.apply_graph_edit(E.MentionValue(node, 9))
        s.apply_graph_edit(E.MentionValue(s.mentions()[0][V["node"]], 7))

    restored = run(restore)
    check(a.ids == restored.ids and np.array_equal(a.next_log_probs(), restored.next_log_probs()),
          "restoring the operand restores the full distribution")
    K = E.GRAPH_EDIT_KEYS
    rec = b.record().get(E.GRAPH_EDITS_KEY, [])
    check(len(rec) == 1 and rec[0][K["provenance"]] == E.GRAPH_EDIT_PROVENANCE and rec[0][K["new"]] == "9",
          "the edit is recorded")
    edited = b.mentions()[0][V["node"]]
    check(b.graph().attr(edited, E.GRAPH_EDIT_MARK) == 0, "the edited mention carries the mark on the graph")
    tok = b.mentions()[0][V["token"]]
    refused(lambda: b.apply_graph_edit(E.MentionValue(tok, 1)), "not a mention", "a Token is not a mention")
    refused(lambda: b.apply_graph_edit(E.MentionRepoint(edited, tok)), "held by an open read",
            "the active answer protects the edited mention")
    b.push(m.END, "observed")
    refused(lambda: b.apply_graph_edit(E.MentionRepoint(edited, tok)), "not a Result", "a re-point to a Token")
    refused(lambda: b.apply_graph_edit(E.MentionValue(10 ** 9, 1)), "no node", "an unknown node")
    # reading the accounts changes nothing
    c, d = run(), run()
    _ = (d.reads(), d.mentions(), d.graph())
    check(np.array_equal(c.next_log_probs(), d.next_log_probs()) and c.record() == d.record(),
          "reading the accounts changes nothing")


def part4(make):
    """Token edits through apply_graph_edit: typed refusals change nothing; an accepted edit of a completed
    sentence's Token is recorded and marked."""
    tmp = tempfile.mkdtemp()
    try:
        m, new = make(tmp)
        s = new()
        s.push_text("the dog ran to the park")
        end = m.engine.v
        s.push(end)
        s.push_text("the cat")
        toks = s.graph().nodes_of("token")
        ids, rec = list(s.ids), s.record()
        word = m.index["cat"]

        def typed(edit, exc, what, node=None, token=None):
            try:
                s.apply_graph_edit(edit)
                check(False, f"{what} (not refused)")
            except exc as e:
                check(isinstance(e, E.GraphEditRefused) and isinstance(e, ValueError) and e.node == node
                      and e.token == token, f"{what} ({e})")
            check(s.ids == ids and s.record() == rec, f"{what}: nothing changed")

        typed(E.TokenSet(toks[-1], word), E.TokenInOpenSentence, "a Token of the open sentence", node=toks[-1])
        end_node = toks[ids.index(end)]
        typed(E.TokenSet(end_node, word), E.EndTokenEdit, "END's Token")
        typed(E.TokenSet(toks[0], end), E.EndTokenEdit, "END as the new word")
        typed(E.TokenSet(toks[0], end + 5), E.TokenOutsideVocabulary, "a token outside the vocabulary",
              token=end + 5)
        typed(E.TokenSet(10 ** 9, word), E.NotATokenNode, "a node that is not a Token",
              node=E.StampedNode(10 ** 9, 0))
        try:
            s.apply_graph_edit((toks[0], word))
            check(False, "a tuple is not an edit request")
        except TypeError:
            check(True, "a tuple is not an edit request")
        diag = s.story_diagnostics()
        check(diag["indexes"] is None, "the story's stores are indexes of its Token nodes")
        s.apply_graph_edit(E.TokenSet(toks[0], word))
        check(s.story_diagnostics()["indexes"] is None, "after a Token edit the stores are rebuilt indexes")
        K = E.GRAPH_EDIT_KEYS
        got = s.record().get(E.GRAPH_EDITS_KEY, [])
        check(len(got) == 1 and got[0][K["kind"]] == K["token_set"] and got[0][K["node"]] == s.graph().nodes_of("token")[0]
              and got[0][K["new"]] == word and got[0][K["provenance"]] == E.GRAPH_EDIT_PROVENANCE,
              "a Token edit is recorded")
        gr = s.graph()
        check(gr.attr(gr.nodes_of("token")[0], E.GRAPH_EDIT_MARK) == 0, "the edited Token carries the mark")
        check(s.ids == ids, "the text is held constant")
        check(np.isfinite(s.next_log_probs()).any(), "the session reads on after the edit")
        # the edit is a reconstruction: the session is what one given the edited text from the start is
        fresh = new()
        for t in [word] + ids[1:]:
            fresh.push(t)
        check(np.array_equal(s.next_log_probs(), fresh.next_log_probs()),
              "the edited session reads as a session given the edited text")
        D = E.STORY_DIAGNOSTICS_KEYS
        diag = s.story_diagnostics()
        check(diag[D["indexes"]] is None, "the reconstructed stores are indexes of the Token nodes")
        check(diag[D["replay"]] is None, f"the edited session is its own reconstruction ({diag[D['replay']]})")
        # node ids are read in the epoch they were taken in: an authoritative id of epoch 0 (a Token's) still names
        # the same Token; an id taken now needs no epoch
        check(s.record().get(E.RECORD_EPOCH, 0) == 1, "the edit's reconstruction is epoch 1")
        s.push_text(" and")  # the next word: no read is open
        check(isinstance(toks[1], E.StampedNode) and toks[1].epoch == 0, f"the graph hands out stamped ids ({toks[1]!r})")
        s.apply_graph_edit(E.TokenSet(toks[1], word))
        now = s.graph().nodes_of("token")[1]
        check(now.epoch == 2 and s.graph().token(now) == word, "the epoch-0 Token id edited the same Token")
        try:
            s.apply_graph_edit(E.TokenSet(E.StampedNode(now.node, 7), word))
            check(False, "an epoch not reached is refused")
        except E.UnknownEpoch:
            check(True, "an epoch not reached is refused (UnknownEpoch)")
        try:
            s.apply_graph_edit(E.TokenSet(now.node, word))
            check(False, "a bare id after a reconstruction is refused")
        except E.UnstampedId as e:
            check(e.node == now.node, "a bare id after a reconstruction is refused (UnstampedId)")
        # the reconstruction's refusals, by name and kind
        kinds = E.RECONSTRUCTION_REFUSAL_KINDS
        check(not hasattr(E, "PolicyNotForkable") and "policy_not_forkable" not in kinds,
              "every read policy gives its initial state: no unforkable refusal")
        check({"target_gone", "target_changed", "ambiguous_identity",
               "authoritative_state_differs"} <= set(kinds), f"the refusal kinds are named ({kinds})")
        check(all(issubclass(c, E.ReconstructionRefused) for c in
                  (E.ReconstructionConflict, E.AmbiguousIdentity)),
              "the reconstruction's refusals are ReconstructionRefused")
        check(all(issubclass(c, E.GraphEditRefused) and issubclass(c, ValueError) for c in
                  (E.ReconstructionRefused, E.StaleNodeId)), "and graph-edit refusals (ValueErrors)")
    finally:
        shutil.rmtree(tmp)


def part5(ck):
    """A Token edit through qlm.block.Session on a delivered checkpoint (QLM_BASE_CK, e.g. DEL4-base-1's 08a5777f): its
    numeric read's policy (the checkpoint's own: read templates, or a registered factory) gives its initial state, so
    the edit is reconstructed, and the edited session reads as one given the edited text."""
    m = qlm.load(ck)
    text = ["Lily had a red ball .", "She gave it to Tom ."]
    s = m.session()
    ids = []
    for sentence in text:
        ids += m.encode(" " + sentence if ids else sentence)
    for t in ids:
        s.push(t, "observed")
    s.push(m.engine.v, "observed")  # END: the sentences are complete
    s.push_text("Tom")  # the next word: no read is open
    toks = s.graph().nodes_of("token")
    at = ids.index(m.index["red"])
    blue = m.index["blue"]
    s.apply_graph_edit(E.TokenSet(toks[at], blue))  # must be reconstructed: any refusal fails the test
    check(True, "a Token edit on the checkpoint is reconstructed")
    fresh = m.session()
    for t in ids[:at] + [blue] + ids[at + 1:] + [m.engine.v]:
        fresh.push(t, "observed")
    fresh.push_text("Tom")
    check(np.array_equal(s.next_log_probs(), fresh.next_log_probs()),
          "the edited session reads as a session given the edited text")
    D = E.STORY_DIAGNOSTICS_KEYS
    check(s.story_diagnostics()[D["replay"]] is None, "the edited session is its own reconstruction")
    part5_mentions(m)


def part5_mentions(m):
    """A mention edit after a Token edit on the checkpoint (mid-training's TR-v1 repro, 17 Dec): a mention id taken
    after the reconstruction is read as it is; a mention id of epoch 0 is stale (mentions are derived)."""
    K = E.GRAPH_VIEW_KEYS
    s = m.session()
    s.push_text("Question: Jo has 2 hats and 5 caps. How many does Jo have?\nAnswer:")
    s.next_log_probs()
    s.push_text(" 7")
    s.push(m.engine.v, "observed")
    s.push_text(" the")
    before = [x[K["node"]] for x in s.mentions()]
    check(len(before) > 0, f"the question's numbers are mentions ({before})")
    s.apply_graph_edit(E.TokenSet(s.graph().nodes_of("token")[1], m.index["the"]))
    s.push_text(" the")
    epoch = s.record().get(E.RECORD_EPOCH, 0)
    check(epoch == 1, f"one reconstruction ({epoch})")
    after = [x[K["node"]] for x in s.mentions()]
    check(after[0].epoch == 1, f"mentions are stamped with the current epoch ({after[0]!r})")
    try:
        s.apply_graph_edit(E.MentionValue(after[0].node, 3))
        check(False, "a bare mention id after a reconstruction is refused")
    except E.UnstampedId:
        check(True, "a bare mention id after a reconstruction is refused (UnstampedId)")
    s.apply_graph_edit(E.MentionValue(after[0], 3))
    check(s.mentions()[0][K["value"]] == 3, "a mention id taken after the reconstruction is accepted")
    # the graph copy reads a node in its own epoch only: an id is never read as a bare number
    gr = s.graph()
    check(gr.kind(after[0]) is not None, "the graph copy reads a StampedNode of its epoch")
    for bad, exc, what in ((before[0], E.StaleNodeId, "an earlier epoch's id"),
                           (after[0].node, E.UnstampedId, "a bare id")):
        try:
            gr.kind(bad)
            check(False, f"the graph copy refuses {what}")
        except exc:
            check(True, f"the graph copy refuses {what} ({exc.__name__})")
    try:
        [0, 1][before[0]]
        check(False, "a StampedNode is not an index")
    except TypeError:
        check(True, "a StampedNode is not an index (no __index__)")
    try:
        s.apply_graph_edit(E.MentionValue(before[0], 4))
        check(False, "a mention id of epoch 0 is stale")
    except E.StaleNodeId as e:
        check(e.node == before[0], "a mention id of epoch 0 is stale (StaleNodeId, .node its StampedNode)")


def part6(make):
    """The control edit (ControlEdge, an edge of a relation no read addresses): every later log-probability is
    bit-identical to an unedited twin's, the edge is recorded, and a non-Token end is refused, typed, with nothing
    changed."""
    tmp = tempfile.mkdtemp()
    try:
        m, new = make(tmp)
        s, twin = new(), new()
        end = m.engine.v
        for t in (s, twin):
            t.push_text("the dog ran to the park")
            t.push(end)
            t.push_text("the cat")
        toks = s.graph().nodes_of("token")
        ids, rec = list(s.ids), s.record()
        try:
            s.apply_graph_edit(E.ControlEdge(toks[0], 10 ** 9))
            check(False, "a control edge to a non-Token (not refused)")
        except E.NotATokenNode as e:
            check(e.node == E.StampedNode(10 ** 9, 0), f"a control edge to a non-Token is refused ({e})")
        try:
            s.apply_graph_edit(E.ControlEdge(toks[0], toks[0]))
            check(False, "a control self-loop (not refused)")
        except E.GraphEditRefused as e:
            check(e.node == toks[0], f"a control self-loop is refused ({e})")
        check(s.ids == ids and s.record() == rec, "the refused control edits changed nothing")
        s.apply_graph_edit(E.ControlEdge(toks[0], toks[3]))
        edits = s.record()[E.GRAPH_EDITS_KEY]
        check(len(edits) == 1 and edits[0][E.GRAPH_EDIT_KEYS["kind"]] == E.GRAPH_EDIT_KEYS["control_edge"],
              "the control edge is recorded")
        same = True
        for w in ["ran", "to", "the", "park"]:
            a, b = np.asarray(s.next_log_probs()), np.asarray(twin.next_log_probs())
            same &= np.array_equal(a.view(np.uint64), b.view(np.uint64))
            t = m.index[w]
            same &= s.push(t) == twin.push(t)
        check(same, "every later log-probability is bit-identical to the unedited twin's")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# on the small native model the Rust CLI fits: no published checkpoint
print("native model, exact memory")
part1(native_composed)
part4(native_composed)
part6(native_composed)
base = os.environ.get("QLM_BASE_CK")
if base:
    part5(base)
else:
    print("skip part 5: QLM_BASE_CK not set")
ck = os.environ.get("QLM_NUMERIC_CK")
if ck:
    part2(ck)
else:
    print("skip part 2: QLM_NUMERIC_CK not set")
print("PASS" if not FAILS else f"FAIL {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
