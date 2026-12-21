"""``Model.session()``: a document over a checkpoint's whole composition (the base model, the stages of its
composition section and the stages above the open vocabulary), with text in and text out.

    import qlm
    model = qlm.load(path)                  # a checkpoint with a composition section
    s = model.session()
    s.push_text("Question: What is 23 minus 45?\\nAnswer:")
    s.generate(max_tokens=20)               # greedy, up to the end of the line
    s.trace()                               # the account of each value the numeric read emitted

Every prediction is the engine's (``qlm.transitional.ComposedSession``). The one part that is not: a checkpoint whose numeric read
needs a derivation policy names it (its ``read_policy`` section: a name, a description of what its parameters mean,
the parameters). The policy is registered by name, ``qlm.transitional.register_read_policy(name, factory)``, by whoever provides
it (e.g. a research layer); ``factory(params, description, vocab)`` returns ``begin(frame_text) -> policy(level, items)``
(``items`` as ``qlm.transitional.derive``'s policy receives them). Or pass ``read_policy=`` (a ``begin`` callable) to
``Model.session`` directly.
"""
import numpy as np

# TRANSITIONAL: the named read-policy registry, for a checkpoint whose read_policy section has no read_templates
# section: its derivation policy is Python code registered under its name. With read_templates the engine scores the
# derivations itself (qlm-block quantity::scorer) and nothing is registered.
_POLICIES = {}


def register_read_policy(name, factory):
    """Register the derivation policy a checkpoint's ``read_policy`` section names: ``factory(params, description,
    vocab)`` (``params`` {name: array} from the checkpoint, ``vocab`` its vocabulary in id order) returns
    ``begin(frame_text) -> policy(level, items) -> scores``."""
    if not callable(factory):
        raise TypeError("factory must be callable")
    _POLICIES[name] = factory


def read_policies():
    """Names of the registered derivation policies."""
    return sorted(_POLICIES)


def policy_for(sections, vocab):
    """The registered policy for a checkpoint's read_policy section, built from its parameters (None without one,
    and where the checkpoint has read templates: the engine then scores the derivations itself)."""
    rp = sections.read_policy()
    if rp is None or sections.read_templates() is not None:
        return None
    f = _POLICIES.get(rp["name"])
    if f is None:
        raise LookupError(f"the checkpoint's numeric read needs the derivation policy {rp['name']!r}; register it "
                          f"with qlm.transitional.register_read_policy (registered: {read_policies() or 'none'})")
    return f(rp["params"], rp["description"], vocab)


class Session:
    """One document: ``push_text`` (a prompt, pushed unscored), ``generate`` (greedy), ``score_text`` (log-probability
    of a continuation), ``next_log_probs``, ``trace``. Ids are those of ``model.encode``."""

    def __init__(self, model, composition, max_tokens, read_policy, admission=None, allowance=None):
        self.model = model
        self._s = composition.session(model.engine, max_tokens, read_policy=read_policy, admission=admission,
                                      allowance=allowance)
        self.ids = []

    def push(self, tok, origin=None):
        """Push one id (scored); returns its log-probability (nats). ``origin`` says what produced it ("observed":
        given text, "statistical": sampled from the model, ...); an admission policy needs it."""
        lp = self._s.push(int(tok), origin)
        self.ids.append(int(tok))
        return lp

    def push_text(self, text, origin="observed"):
        """Push a text's ids unscored (a prompt, unless ``origin`` says otherwise); returns the ids."""
        ids = self.model.encode(text)
        for t in ids:
            self._s.push_unscored(int(t), origin)
            self.ids.append(int(t))  # one by one: a refusal leaves exactly what the engine's document holds
        return ids

    def score_text(self, text):
        """Log-probability (nats) of a given continuation's ids, each pushed (as observed) after its distribution."""
        total = 0.0
        for t in self.model.encode(text):
            self._s.next_log_probs()
            total += self.push(t, "observed")
        return total

    def next_log_probs(self):
        return np.asarray(self._s.next_log_probs())

    def generate(self, max_tokens=20, stop_at_end=True):
        """Greedy continuation (the most probable id, the lowest on ties), up to ``max_tokens`` ids or, with
        ``stop_at_end``, the end token (included). Returns the continuation's text. Each step is the engine's
        (``ComposedSession.greedy``)."""
        stop, out = self.model.END if stop_at_end else None, []
        for _ in range(max_tokens):
            out += [int(t) for t in self._s.greedy(1, stop=stop)]
            self.ids.append(out[-1])  # one by one: a refusal leaves exactly what the engine's document holds
            if out[-1] == stop:
                break
        return self.model.decode(out)

    def trace(self):
        """The account of each value the numeric read emitted (generated or scored values; see
        ``qlm.transitional.ComposedSession.trace``)."""
        return self._s.trace()

    def next_with_evidence(self):
        """Return log probabilities and evidence together on the first read.
        Opens the ordinary read, including its edit restrictions. Use evidence()
        for an already read position. Push the observed id before reading again.
        """
        return self._s.next_with_evidence()

    def evidence(self, position):
        """Read evidence before zero-based pushed id position, or now at len(ids).
        Candidate values are pre-projection. Each route term refers to the candidate
        by list index. Story offsets identify distance groups in the retrieved row.
        Node ids are local to the returned position and epoch.
        "uncovered_steps" identifies executed steps lacking verified terms by
        family, zero-based order index, step, substage and policy_id. Base
        readout coverage is reported separately from retrieved vectors.
        "refused" distinguishes not_covered from
        not_at_position. An uncovered step may have left the row unchanged.
        """
        return self._s.evidence(position)

    def reads(self):
        """The account of every numeric read that kept a Goal, said or not (a read that kept none, gated off or offering
        nothing, is not listed): [{step, goal, operands, results,
        committed, said}] with node ids. ``results`` lists every Result the read wrote (said, committed or orphaned)
        with its probability; ``said`` each saying in answer ({token, expresses, author}). Reading it changes nothing."""
        return self._s.reads()

    def graph(self):
        """A copy of the session's working graph now (a ``qlm.Graph``): reading it changes nothing, and writing to it
        does not reach the session (use ``apply_graph_edit``)."""
        return self._s.graph()

    def mentions(self):
        """The quantity mentions the numeric read wrote, in Token order: [{node, token, value, is}]."""
        return self._s.mentions()

    def slot_state(self):
        """The stack's slot memory {key: {slot class: (value, write time)}} as it stands on the graph, or None without a
        slot read (read-only)."""
        return self._s.slot_state()

    def apply_graph_edit(self, edit):
        """Intervention between pushes, through the one graph-edit entry point. ``edit`` is a typed request from
        ``qlm.observe``:

        - ``TokenSet(node, token)``: a completed sentence's Token takes another word of the base vocabulary. Refused
          with a ``qlm.observe.GraphEditRefused`` subclass naming the reason (``TokenInOpenSentence``,
          ``EndTokenEdit``, ``SpelledWordEdit``, ``TokenOutsideVocabulary``, ``TokenMentionsQuantity``,
          ``TokenHeldByOpenRead``, ``NotATokenNode``, ``RegionOpenEdit``), with its ``node`` and ``token``. The edit is
          a reconstruction: the session's committed transitions are run again with the word, and the result replaces
          the session whole, so everything derived from the word is what a session given the edited text derives.
          Refused, with nothing changed, by ``ReconstructionRefused`` (``kind``, ``key``): ``ReconstructionConflict``
          when an earlier intervention's target is gone or changed, ``AmbiguousIdentity`` when an entity cannot be
          told apart after the edit (a Python read-policy factory is called again for every read of a reconstruction,
          so it must be a function of its text), and kind
          ``authoritative_state_differs`` when the edit would change a committed Result.
        - Node ids: the session hands out ``qlm.observe.StampedNode`` (``node``, ``epoch``: the reconstruction epoch it
          was taken in; each accepted Token edit is one, ``record()[qlm.observe.RECORD_EPOCH]``) from ``mentions()``,
          ``reads()``, ``graph()``, ``record()`` and refusals, and a request reads each id in its own epoch: an
          authoritative node's (a Token, a committed Result) resolves to the same node; a derived node's of an earlier
          epoch is refused with ``StaleNodeId``; an epoch not reached with ``UnknownEpoch``. A bare int is read only
          at epoch 0; after a reconstruction it is refused with ``UnstampedId`` (it could name whatever holds that
          number now). Nothing is changed by a refusal.
        - ``MentionValue(mention, value)``: a mention takes a value (int or Fraction). Refused for a node that is not a
          mention, a value that is not a number and a mention identified with a Result.
        - ``MentionRepoint(mention, to)``: a mention is identified with the earlier committed Result ``to``. Refused
          for a node that is not a mention, and for a target that is not a committed Result, was written after the
          mention, is derived from it, or would pass the edge budget.
          A mention edit is refused with ``qlm.observe.HeldByOpenRead`` (a ValueError with ``mention``, ``goal`` and
          ``token``) while a read depends on the mention, else with a ValueError.
        - ``SlotSet(key, slot_class, value)``: slot ``slot_class`` of entity ``key`` (a token id) takes the word
          ``value`` (a value, or a reverse link's subject: a word always sits in its own slot class), at the memory's
          clock (the newest fact of its key). Refused without a slot read, for a word outside the vocabulary, a class
          outside the memory's, a word of another class, an entity as its own value, and past the graph's budgets.
        - ``SlotMove(key, slot_class, to_key)``: the value moves to the same slot of ``to_key`` (replacing what it
          held), at the memory's clock. Refused without a slot read, for a word outside the vocabulary, the same
          entity and an empty slot, and inside an open spelled word.
        - ``SlotClear(key, slot_class)``: the slot is emptied. Refused without a slot read, for a word outside the
          vocabulary and an empty slot, and inside an open spelled word.
          Every slot edit succeeds whether or not an earlier read depends on the value it ends: that value stays
          readable as history, and what was read from it is no longer eligible. A slot edit is refused with a ValueError. Reverse links are not maintained: each is a slot of its own, set,
          moved or cleared like any other.
        - ``ControlEdge(from_, to)``: an edge of ``control.unused``, a relation no read addresses, between two Token
          nodes: the control arm of a graph-dependence comparison (predictions afterwards are expected bit-identical).
          Refused with ``NotATokenNode``, ``RegionOpenEdit`` or ``GraphEditRefused`` (a self-loop, a duplicate, past a budget).
          A control comparison holds only while no budget binds: it asserts equal refusals as well as probabilities.

        Every edit is checked whole before anything changes (a refused edit changes nothing), and refused after a
        failed push or during a push or a read. An accepted edit is recorded in ``record()[qlm.observe.GRAPH_EDITS_KEY]``
        with provenance "intervention", never as produced, and every node it edited carries
        ``qlm.observe.GRAPH_EDIT_MARK``. A session with edits makes no fitting rows."""
        self._s.apply_graph_edit(edit)

    def story_diagnostics(self):
        """The story's stores at the current position, for diagnosis: {"indexes": None when every store the story keeps
        beside its Token nodes is their index, else {"store", "error"}; "split": {"block", "terms": [{"kind":
        "lookup" or "decayed", "contribution"}], "base", "corrected"}} (block plus the contributions, added in order,
        is base bit for bit; corrected is the story corrections applied to base)."""
        return self._s.story_diagnostics()

    def record(self):
        """What produced this session's results, for a run's record: the model's id and changes, the engine revision and
        the admission policy (or "off"), and what the model's id does not cover: the composition's checkpoint and the
        numeric read's policy, "untracked" where that is Python code (a registered or given ``read_policy``)."""
        return self._s.record()

    @property
    def text(self):
        return self.model.decode(self.ids)

    @property
    def broken(self):
        """Whether the session has ended: a request failed and could not be rolled back (an engine fault). Any other
        refused read, push or edit is rolled back to the committed transitions, and the session goes on."""
        return self._s.broken

    @property
    def words(self):
        """The word stream the stages above the open vocabulary read."""
        return self._s.words

    @property
    def stages(self):
        return self._s.stages
