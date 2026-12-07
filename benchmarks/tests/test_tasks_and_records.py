"""Scoring functions of the custom tasks, the scorecard's metric selection and the registry's structure."""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tasks"))

import utils  # noqa: E402  (tasks/utils.py)
from qlm_bench import registry, scorecard  # noqa: E402

DOC = {"story": "[Clarence]'s granddaughter, [Emily], was busy helping her brother, [Michael], move to college.",
       "query": "('Clarence', 'Michael')", "target_text": "grandson"}


def test_clutrr_prompt_and_target():
    t = utils.clutrr_text(DOC)
    assert "[" not in t and t.endswith("Answer: Michael is Clarence's")
    assert utils.clutrr_choices(DOC)[utils.clutrr_target(DOC)] == "grandson"
    assert len(utils.CLUTRR_RELATIONS) == 18


def test_svamp_numeric_match():
    doc = {"Answer": "27.0"}
    assert utils.svamp_process(doc, ["27 birds"]) == {"exact_match": 1.0, "answer_found": 1.0}
    assert utils.svamp_process(doc, ["about 1,027"]) == {"exact_match": 0.0, "answer_found": 1.0}
    assert utils.svamp_process(doc, ["many"]) == {"exact_match": 0.0, "answer_found": 0.0}
    assert utils.svamp_target({"Answer": "27.0"}) == "27" and utils.svamp_target({"Answer": "2.5"}) == "2.5"


def test_group_metric_is_size_weighted():
    spec = {"task": "arithmetic", "group": True, "subtasks": ["a", "b"], "metric": "acc"}
    rec = {"results": {"a": {"acc,none": 1.0}, "b": {"acc,none": 0.0}},
           "n_samples": {"a": {"effective": 3}, "b": {"effective": 1}}}
    assert scorecard.primary(rec, spec) == (0.75, 4)


def test_cells_keep_failures_and_unrun():
    spec = {"task": "x", "metric": "acc"}
    assert scorecard.cell(None, spec)["status"] == "missing"
    assert scorecard.cell({"status": "not-run", "reason": "r"}, spec) == {"status": "not-run", "reason": "r"}
    assert scorecard.fmt({"status": "ok", "value": 0.0, "expressible": 0.16}, spec) == "0.0% (≤16%)"


def test_registry_has_every_track_and_reasons():
    reg = registry.build()["models"]
    keys = {m["key"] for m in reg}
    assert {"qlm-bc", "qlm-fr", "qlm-mid-capabilities", "qlm-combined", "qwen3-0.6b-base"} <= keys
    assert all(m.get("reason") for m in reg if m["status"] != "evaluable")
    assert all(len(m["revision"]) == 40 for m in reg if m["track"] == "reference")
    json.dumps(reg)


def test_paired_comparison(tmp_path, monkeypatch):
    from qlm_bench import compare

    monkeypatch.setattr(compare, "ART", str(tmp_path))
    for key, accs in (("cand", [1, 1, 0, 1]), ("base", [1, 0, 0, 0])):
        d = tmp_path / "full" / key
        d.mkdir(parents=True)
        (d / "t.samples.jsonl").write_text("".join(json.dumps({"doc_id": i, "acc": a}) + "\n" for i, a in enumerate(accs)))
    p = compare.paired("cand", "base", "t")
    assert p["n"] == 4 and p["difference"] == 0.5 and p["candidate_only_right"] == 2 and p["baseline_only_right"] == 0
    assert compare.paired("cand", "missing", "t") is None
