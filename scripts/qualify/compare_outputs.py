"""Compares what two engine revisions answer to the same requests, where one has lexical form nodes and one may not.

    python3 scripts/qualify/compare_outputs.py BASE.jsonl HEAD.jsonl

Each file is what the example `crates/qlm-api/examples/outputs.rs` wrote, built at that revision. Form nodes move the
ids of the nodes made after them, and nothing else. So a node id in a field of NODE_FIELDS is replaced, on both sides,
by its rank among the nodes that are not forms, and then every byte must be equal: predictions, log-probabilities,
text, refusals and every field not listed are compared as they are. Never add a field here to hide a difference: it
must hold a working-graph node id and nothing else. There are three other exceptions, each printed:
- the build's own stamp in a record (REVISION_FIELDS): each file must carry one revision throughout;
- the copy read's `policy_id`, which names the version of its meaning: each file must carry one throughout;
- the copy read's `terms.unresolved`, where only one of the two revisions reports it.
Exit 1: they differ.
"""
import json
import sys
from bisect import bisect_left

# A session record's edits.
_EDITS = [
    "interventions.*.mention",
    "interventions.*.from",
    "interventions.*.to",
    "interventions.*.node",
    "interventions.*.changes.*.source",
    "interventions.*.changes.*.old",
    "interventions.*.changes.*.new",
]
# `PositionEvidence::to_json`.
_EVIDENCE = [
    "tokens.*.0",
    "reads.*.candidates.*.node",
    "numeric.goal",
    "numeric.chosen",
    "numeric.terms.*.node",
    "numeric.terms.*.terms.*.node",
    "decisions.*.terms.places.*.node",
    "decisions.*.terms.places.*.successor",
    "decisions.*.terms.unresolved.*",
    "decisions.*.terms.uses.*.node",
    "decisions.*.terms.paths.*.query",
    "decisions.*.terms.paths.*.source",
    "decisions.*.terms.paths.*.destination",
    "decisions.*.terms.paths.*.activation",
    "decisions.*.terms.paths.*.veto",
    *("provenance." + f for f in _EDITS),
]
# `ValueTrace::graph_account`, in an answer with "derivations".
_ACCOUNT = [
    "goal",
    "results.*.node",
    "results.*.derived_from.*.node",
    "said.*.token",
    "said.*.responds_to",
    "said.*.expresses.*.node",
]
# One observed position of an answer with "distribution".
_ROW = ["links.*.1", "links.*.2", *("evidence." + f for f in _EVIDENCE)]
# `qlm run` and the `model.run`, `session.open` and `graph.explain` calls.
ANSWER = [
    *("record." + f for f in _EDITS),
    *("reads.*.graph." + f for f in _ACCOUNT),
    *("distribution." + f for f in _ROW),
    *("interventions.*." + f for f in _ROW),
]
# The Python session's `mentions()` and `reads()`.
_MENTIONS = ["node", "token", "is", "identities.Ok.*.0"]
_READS = ["goal", "operands.*", "results.*.0", "committed.*", "held.*", "said.*.token", "said.*.expresses.*"]
NODE_FIELDS = [
    *("answer." + f for f in ANSWER),
    *("evidence." + f for f in _EVIDENCE),
    *("read.evidence." + f for f in _EVIDENCE),
    *("mentions.*." + f for f in _MENTIONS),
    *("reads.*." + f for f in _READS),
    *("record." + f for f in _EDITS),
]

# Which build wrote a record.
_RECORDS = [
    "answer.record",
    "answer.distribution.evidence.provenance",
    "answer.interventions.*.evidence.provenance",
    "evidence.provenance",
    "read.evidence.provenance",
    "record",
]
REVISION_FIELDS = [f"{r}.engine_revision" for r in _RECORDS]
_REVISION = "revision"
# The decision whose version may differ, and the report its version 2 adds.
_COPY = "copy"
_COPY_POLICY = "copy policy"
_UNRESOLVED = "unresolved"


class Different(Exception):
    pass


class Float(str):
    """A number with a fraction or exponent, as it was written."""


def _tree(rules):
    root = {}
    for fields, rule in rules:
        for f in fields:
            at = root
            for part in f.split("."):
                at = at.setdefault(part, {})
            at[""] = rule
    return root


_NODE, _BUILD = "node", "build"
_FIELDS = _tree([(NODE_FIELDS, _NODE), (REVISION_FIELDS, _BUILD)])


class Side:
    """One file: the one revision its records name, and the one policy of its copy read."""

    def __init__(self):
        self.stamps = {}

    def stamp(self, value, path, what=_REVISION):
        held = self.stamps.setdefault(what, value)
        if held != value:
            raise Different(f"{path}: {what} {value} in a file of {held}")
        return what


def _rank(node, forms, path):
    if node is None:
        return None
    if type(node) is not int:
        raise Different(f"{path}: a node field holds {node!r}")
    i = bisect_left(forms, node)
    if i < len(forms) and forms[i] == node:
        raise Different(f"{path}: node {node} is a form")
    return node - i


def _ranked(x, at, forms, path, side):
    """`x` with the ids in listed fields replaced by their rank."""
    if at is None:
        return x
    if "" in at:
        return _rank(x, forms, path) if at[""] == _NODE else side.stamp(x, path)
    if type(x) is dict:
        return {k: _ranked(v, at.get(k), forms, f"{path}.{k}", side) for k, v in x.items()}
    if type(x) is list:
        return [_ranked(v, at.get("*", at.get(str(i))), forms, f"{path}[{i}]", side) for i, v in enumerate(x)]
    return x


def _difference(a, b, path):
    """The first place two values differ, or None."""
    if type(a) is not type(b):
        return f"{path}: {a!r} and {b!r}"
    if type(a) is dict:
        if list(a) != list(b):
            return f"{path}: fields {sorted(set(a) ^ set(b)) or 'in another order'}"
        pairs = ((f"{path}.{k}", a[k], b[k]) for k in a)
    elif type(a) is list:
        if len(a) != len(b):
            return f"{path}: {len(a)} and {len(b)} items"
        pairs = ((f"{path}[{i}]", x, y) for i, (x, y) in enumerate(zip(a, b)))
    else:
        return None if a == b else f"{path}: {a!r} and {b!r}"
    return next((d for p, x, y in pairs if (d := _difference(x, y, p))), None)


def _line(text, side):
    x = json.loads(text, parse_float=Float)
    forms = x.pop("forms")
    if forms != sorted(set(forms)):
        raise Different("forms: not node ids in order")
    x["output"] = _ranked(x["output"], _FIELDS, forms, f"request {x['request']} {x['stage']}", side)
    return x


def _excepted(a, b, one, two, path):
    """Drops from two evidence decisions what the copy read's version changes."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x.get("family") != _COPY or y.get("family") != _COPY:
            continue
        for d, side in ((x, one), (y, two)):
            d["policy_id"] = side.stamp(d["policy_id"], f"{path}[{i}]", _COPY_POLICY)
        if (_UNRESOLVED in x["terms"]) != (_UNRESOLVED in y["terms"]):
            for d in (x, y):
                d["terms"].pop(_UNRESOLVED, None)


def _evidence_of(output):
    """Every position's evidence in a line's output, in order."""
    answer = output.get("answer") or {}
    rows = [output, output.get("read"), answer.get("distribution"), *(answer.get("interventions") or [])]
    return [r["evidence"] for r in rows if type(r) is dict and r.get("evidence")]


def compare(base, head):
    """Raises [Different] at the first difference between two runs' lines; returns each run's stamps."""
    if len(base) != len(head):
        raise Different(f"{len(base)} and {len(head)} lines")
    one, two = Side(), Side()
    for a, b in zip(base, head):
        a, b = _line(a, one), _line(b, two)
        at = f"request {a['request']} {a['stage']}"
        for x, y in zip(_evidence_of(a["output"]), _evidence_of(b["output"])):
            _excepted(x.get("decisions") or [], y.get("decisions") or [], one, two, f"{at} decisions")
        d = _difference(a, b, at)
        if d:
            raise Different(d)
    return one.stamps, two.stamps


def main(argv):
    if len(argv) != 3:
        sys.exit(__doc__)
    base, head = ([l for l in open(p, encoding="utf-8") if l.strip()] for p in argv[1:])
    if not base:
        sys.exit("nothing to compare")
    try:
        stamps = compare(base, head)
    except Different as e:
        sys.exit(f"DIFFERENT: {e}")
    print(f"identical: {len(base)} outputs; node ids by rank in {len(NODE_FIELDS)} listed fields, all else as written")
    for what in stamps[0].keys() | stamps[1].keys():
        print(f"{what}: {stamps[0].get(what)} and {stamps[1].get(what)}")


if __name__ == "__main__":
    main(sys.argv)
