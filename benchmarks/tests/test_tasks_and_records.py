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


def test_svamp_leading_minus_is_a_sign():
    mark = lambda answer, text: utils.svamp_process({"Answer": answer}, [text])
    assert mark("23", "- 23") == {"exact_match": 0.0, "exact_match_v1_0": 1.0, "answer_found": 1.0}
    assert mark("-23", " -  23 left")["exact_match"] == 1.0 and mark("-23", "-23")["exact_match"] == 1.0
    assert mark("10", "10 - 3")["exact_match"] == 1.0 and mark("3", "Tom - 3 cups")["exact_match"] == 1.0
    assert mark("3", "- none")["answer_found"] == 0.0


def test_svamp_numeric_match():
    doc = {"Answer": "27.0"}
    assert utils.svamp_process(doc, ["27 birds"]) == {"exact_match": 1.0, "exact_match_v1_0": 1.0, "answer_found": 1.0}
    assert utils.svamp_process(doc, ["about 1,027"]) == {"exact_match": 0.0, "exact_match_v1_0": 0.0, "answer_found": 1.0}
    assert utils.svamp_process(doc, ["many"]) == {"exact_match": 0.0, "exact_match_v1_0": 0.0, "answer_found": 0.0}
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


def _candidate_repo(tmp_path):
    """A research repository with a spec, one code file and its FROZEN.sha256 manifest, committed."""
    import hashlib
    import subprocess

    from qlm_bench import run

    repo = tmp_path / "research"
    (repo / "cands").mkdir(parents=True)
    (repo / "v6").mkdir()
    (repo / "cands" / "c.json").write_text('{"spec": 1}')
    (repo / "v6" / "read.py").write_text("X = 1\n")
    lines = [f"{run.sha256(str(repo / rel))}  {rel}" for rel in ("cands/c.json", "v6/read.py")]
    (repo / "cands" / "c.FROZEN.sha256").write_text("\n".join(lines) + "\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.check_call(git[:3] + ["init", "-q"])
    subprocess.check_call(git + ["add", "."])
    subprocess.check_call(git + ["commit", "-qm", "freeze"])
    head = subprocess.check_output(git[:3] + ["rev-parse", "HEAD"], text=True).strip()
    return repo, head, hashlib.sha256((repo / "cands" / "c.FROZEN.sha256").read_bytes()).hexdigest()


def test_candidate_identity_from_sibling_manifest(tmp_path):
    from qlm_bench import run

    repo, head, msha = _candidate_repo(tmp_path)
    ident = run.candidate_identity(str(repo / "cands" / "c.json"), None, env={})
    assert ident["candidate_manifest_sha256"] == msha and ident["candidate_manifest_source"] == "sibling"
    assert ident["candidate_manifest_verified"] is True and ident["candidate_manifest_mismatches"] == []
    assert ident["candidate_git"] == head
    # same spec bytes, different research code: the identity differs and the mismatch is recorded
    (repo / "v6" / "read.py").write_text("X = 2\n")
    changed = run.candidate_identity(str(repo / "cands" / "c.json"), None, env={})
    assert changed["candidate_manifest_verified"] is False and changed["candidate_git"] == head + "-dirty"
    assert [m["file"] for m in changed["candidate_manifest_mismatches"]] == ["v6/read.py"]


def test_candidate_identity_sources_and_absence(tmp_path):
    import types

    import pytest

    from qlm_bench import run

    repo, head, msha = _candidate_repo(tmp_path)
    m = str(repo / "cands" / "c.FROZEN.sha256")
    env = run.candidate_identity("/nowhere/spec.json", None, env={"QLM_BENCH_CANDIDATE_MANIFEST": m,
                                                                   "QLM_BENCH_CANDIDATE_GIT": "cand-c"})
    assert env["candidate_manifest_source"] == "env" and env["candidate_git"] == "cand-c"
    loader = run.candidate_identity(None, types.SimpleNamespace(candidate_manifest=m, candidate_git=None), env={})
    assert loader["candidate_manifest_source"] == "loader" and loader["candidate_manifest_sha256"] == msha
    none = run.candidate_identity(str(tmp_path / "other.json"), None, env={})
    assert none["candidate_manifest_sha256"] is None and none["candidate_git"] is None
    with pytest.raises(FileNotFoundError):
        run.candidate_identity(None, None, env={"QLM_BENCH_CANDIDATE_MANIFEST": str(tmp_path / "missing")})


def test_babi_labels_are_unambiguous():
    suite = json.load(open(os.path.join(HERE, "suites", "v0.1.json")))
    specs = suite["tasks"] + suite["second_external"] + suite["diagnostics"]
    labels = [scorecard.label(s) for s in specs]
    assert len(set(labels)) == len(labels) and "bAbI" not in labels
    assert scorecard.label("pinned_babi").startswith("bAbI-gen") and "generative" in scorecard.label("pinned_babi")
    assert scorecard.label("qlm_babi_where_2") == "bAbI-where-2 (forced choice, acc)"
    assert scorecard.label("pinned_lambada_openai") == "pinned_lambada_openai"
