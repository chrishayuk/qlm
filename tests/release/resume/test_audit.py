"""Synthetic records for the reporting code. No QLM outputs."""

import unittest
from copy import deepcopy
from audit import audit


def fixture():
    p = dict(use="u", occurrence="a", revision="r")
    q = dict(use="v", occurrence="b", revision="s")
    cap = dict(
        request="req",
        missing="other",
        scope="scope",
        history_digest="h",
        budget_digest="b",
        pin=p,
        available=["a", "b"],
        pending=True,
        executions=[],
        writes=[],
    )
    d = dict(expected_occurrences=["a", "b"], suspended=cap, save_process="one")
    for key, choice in [("cue_only", p), ("superseded", q)]:
        payload = dict(occurrence=choice["occurrence"], field="value", revision="p3")
        e = dict(
            request="req",
            scope="scope",
            other_operand="other",
            consumed=choice,
            consumed_payload=payload.copy(),
            effect="out",
        )
        r = dict(
            restored=cap,
            pre_trigger_executions=[],
            pre_trigger_writes=[],
            trigger="other",
            fresh_fork=dict(occurrence="b", request="probe"),
            post_capture_queries=[],
            old_pin_eligible=choice == p,
            current_pin=choice,
            current_payload=payload,
            executions=[e],
            writes=["out"],
            downstream_effect="out",
            duplicate_executions=[],
            duplicate_writes=[],
            row_digest="same",
        )
        d[key] = dict(
            live=deepcopy(dict(r, process="one")), cold=deepcopy(dict(r, process="two"))
        )
    return d


class Audit(unittest.TestCase):
    def test_consistent(self):
        audit(fixture())

    def test_both_paths_wrong_even_with_identical_output(self):
        for branch, change in [
            (
                "cue_only",
                lambda r: r["executions"][0].update(
                    consumed=dict(r["executions"][0]["consumed"], use="new")
                ),
            ),
            ("cue_only", lambda r: r["fresh_fork"].update(occurrence="a")),
            ("cue_only", lambda r: r.update(post_capture_queries=["lookup"])),
            ("cue_only", lambda r: r.update(duplicate_writes=["out"])),
            ("cue_only", lambda r: r.update(pre_trigger_executions=["early"])),
            ("cue_only", lambda r: r.update(pre_trigger_writes=["early"])),
            (
                "cue_only",
                lambda r: r.update(current_pin=dict(r["current_pin"], revision="r2")),
            ),
            (
                "cue_only",
                lambda r: r["executions"][0]["consumed_payload"].update(revision="p1"),
            ),
            ("superseded", lambda r: r["current_payload"].update(occurrence="a")),
            (
                "superseded",
                lambda r: r["executions"][0]["consumed_payload"].update(
                    field="unrelated"
                ),
            ),
            ("cue_only", lambda r: r.update(downstream_effect="unrelated")),
            ("superseded", lambda r: r.update(old_pin_eligible=True)),
            (
                "superseded",
                lambda r: r["executions"][0].update(consumed=r["restored"]["pin"]),
            ),
            ("superseded", lambda r: r.update(executions=[])),
        ]:
            d = fixture()
            for r in d[branch].values():
                change(r)
            with self.assertRaises(ValueError):
                audit(d)

    def test_cold_divergence(self):
        for change in [
            lambda r: r.update(process="one"),
            lambda r: r.update(row_digest="other"),
            lambda r: r["restored"].update(history_digest="other"),
        ]:
            d = fixture()
            change(d["cue_only"]["cold"])
            with self.assertRaises(ValueError):
                audit(d)
