"""The working graph from Python (R-PY-1/2/3/4): a read-only copy of a session's graph, its mentions, the per-read
accounts, and typed interventions between pushes with the engine's refusals (names from qlm.observe: GRAPH_EDITS_KEY, GRAPH_EDIT_KEYS), each named in the record.

The tests run on the small native model the Rust CLI fits for them (native_fixture.fitted), under the exact memory
composed in that checkpoint. (A format 3 checkpoint holds no slot read and no open vocabulary, so edits of slots and the spelled-word stand-in's refusal are the Rust tests'.) token_reads: a session
without a numeric read has no mentions and no reads, its graph copy is readable, every intervention is refused by name,
and an unedited record has no graph-edit key; a refused push leaves the session usable (`broken` is False). token_edits
edits a completed sentence's Token through apply_graph_edit: typed refusals change nothing, an accepted edit is recorded and
marked, and the story's stores are indexes of the Token nodes before and after it (story_diagnostics). control_edge:
a control edge changes no later log-probability.

A read's hold on its mentions, a mention's edits and the accounts of numeric reads are the Rust tests' (tests/cases:
graph_edit.rs, numeric_offer.rs, numeric_identity.rs): no checkpoint that loads has a numeric read.

    python python/tests/test_graph_view.py
"""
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


def token_reads(make):
    tmp = tempfile.mkdtemp()
    try:
        _, new = make(tmp)
        s = new()
        s.push_text("the dog ran to the")
        token_read_checks(s)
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


def token_read_checks(s):
    check(s.mentions() == [] and s.reads() == [], "no numeric read: no mentions, no reads")
    check(len(s.graph().nodes_of("token")) > 0, "the graph copy holds the document's Tokens")
    tok = s.graph().nodes_of("token")[0]
    refused(lambda: s.apply_graph_edit(E.MentionValue(10 ** 9, 3)), "no node", "a value edit of an unknown node")
    refused(lambda: s.apply_graph_edit(E.MentionValue(tok, 3)), "not a mention", "a value edit of a Token")
    refused(lambda: s.apply_graph_edit(E.MentionRepoint(10 ** 9, tok)), "no node", "a re-point of an unknown node")
    refused(lambda: s.apply_graph_edit(E.MentionRepoint(tok, tok)), "not a mention", "a re-point of a Token")
    # the mention and slot edits raise what their own methods raised before they moved onto apply_graph_edit: exactly a
    # ValueError (a held mention's is HeldByOpenRead)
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


def token_edits(make):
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


def control_edge(make):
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
token_reads(native_composed)
token_edits(native_composed)
control_edge(native_composed)
print("PASS" if not FAILS else f"FAIL {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
