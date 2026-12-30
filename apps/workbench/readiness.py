"""Render the dated review from the public catalogue. No model code or scoring."""
import collections
import json
import subprocess
import sys


def classify(k, e):
    if e["executable"]:
        if e.get("input") == "pinned_jsonl":
            return ("Input required", e["file"] + " · " + e["fixture_sha256"][:12],
                    str(e["steps"]) + " greedy draws maximum", "Diagnostic only. No archived equivalence or candidate selection")
        return {
            "foundation.next.v1": ("Ready", "Ordered input file", "Bucketed loss, fractional credits", "Match all coordinates and vocabulary"),
            "foundation.lt.v1": ("Ready", "82 embedded", "First content and phrase only", "Exclude 10 interventions and two judged cases"),
            "foundation.cap.v1": ("Ready", "3 embedded", "Greedy ID, strict gold rank", "No verdict for missing gold. Two overlap development"),
            "foundation.arithmetic.v1": ("Ready", "1,000 embedded", "One greedy answer", "Absent forms miss. Separate from task means"),
        }.get(k, ("Review", e.get("input", "Unspecified"), "Validate consumer contract", "Worker advertises execution"))
    if k == "lt94":
        return "Adapted", "LT fixture recovered", "END and word mapping absent", "Archive choice, phrase and unrestricted separately"
    if k == "apple":
        return "Blocked", "22 archived", "Observe, Continue, Question", "Four cases share prior context"
    if k.startswith("cap."):
        if k == "cap.canonical":
            return "Adapted", "Canonical fixture recovered", "Original IDs and policy absent", "Exclude absent gold from verdicts"
        return "Blocked", "Archived CAP development", "Restore ID mapping and rank protocol", "Slices reuse the same 845 cases"
    if k.startswith("capq."):
        return "Blocked", "Archived CAPQ pairs", "Choice and open scorer required", "Keep paired 200 × 2 cases and tie policy"
    if k.startswith("design."):
        return "Proposal", e["population"], "No validated task runner", "Freeze population and controls first"
    if k.startswith("diagnostic."):
        local = ".local-tsv." in k
        return ("Blocked", "Supply pinned TSV" if local else "Review 15 controls", "Label likelihood and metric adapter",
                "Development only" if local else "Synthetic control only")
    if k.startswith("reference."):
        note = {
            "binding": "Separate four controls",
            "table5": "Needs qualified eight-task transfer",
            "tiny430": "430 stories with END. Separate from 320",
            "arithmetic.native": "12-token first line differs from greedy ID",
            "svamp.native": "Preserve numeric extraction",
            "babi.slice": "Every fifth example only",
            "generation": "Requires blind ratings and guards",
            "b2y": "Use archived CONFIRM-3 only",
            "compose": "Keep research arms and exposure fixed",
            "growing": "Match raw-word denominator",
        }[k.split(".", 1)[1]]
        return "Reference", "Recover protocol-specific input", "No equivalent public scorer", note
    if k.startswith("dec21."):
        d = e["definition"]
        note = "Archived B2Y " + e["reference"]["score"] + " · " + str(d["items"]) + " items"
        if k == "dec21.arithmetic":
            return "Adapted", "Recovered ten strata", "Different greedy Foundation protocol", note
        return "Measured", "Require original split " + d["sha256"][:10], "Original harness and model required", note
    if k.startswith("ts001"):
        return "Frozen", "Original split", "Requires archived f776fe74 worker", "Do not substitute the current learner"
    if not k.startswith(("v0.1", "babi25.")):
        raise ValueError(k)
    d = e["definition"]
    need = "Restore task scorer and pinned harness"
    if "tinystories" in k:
        need = "Rolling likelihood and OOV rules"
    elif "babi_where" in k:
        need = "Six-way choice and controls"
    elif "mbpp" in k:
        need = "No isolated execution"
    elif "gsm8k" in k:
        need = "Strict and flexible extraction"
    elif "arc_easy" in k:
        need = "Raw and normalised choice"
    elif "clutrr" in k or "prontoqa" in k:
        need = "Label likelihood and fixed order"
    validity = "Keep full population"
    if "smoke" in k:
        validity = "Smoke subset only"
    elif "babi25." in k:
        validity = "Keep stratification and suite identity"
    elif "where" in k:
        validity = "Control rather than open recall"
    return "Registered", "Require " + (d.get("dataset_revision") or "task fixture")[:12], need, validity


def wave(key):
    if key.startswith(("diagnostic.", "reference.table5", "dec21.race", "dec21.mnli",
                       "dec21.snli", "dec21.story_cloze", "dec21.rte", "dec21.qnli")):
        return 3
    if any(token in key for token in ("svamp", "babi", "lambada", "prontoqa", "arc_easy")):
        return 2
    if key.startswith(("foundation.", "cap.", "capq.", "ts001", "lt94", "apple", "reference.tiny")) or any(
            token in key for token in ("arithmetic", "tinystories")):
        return 1
    return 4


def render(items):
    if len({e["id"] for e in items}) != len(items):
        raise ValueError("Duplicate protocol")
    counts = collections.Counter()
    rows = []
    for e in sorted(items, key=lambda e: (not e["executable"], wave(e["id"]), e["id"])):
        k = e["id"]
        state, data, need, validity = classify(k, e)
        counts[state] += 1
        metric = e.get("metric") or "Unspecified"
        source = e.get("source") or e.get("definition", {}).get("source") or e.get("suite") or ""
        if "count" in e:
            source += " (" + str(e["count"]) + ")"
        row = [str(wave(k)), k, state, data, metric, need, validity, source]
        rows.append("| " + " | ".join(str(v).replace("|", " / ").replace("\n", " ") for v in row) + " |")
    print("# Benchmark readiness · Foundation/2")
    print()
    print(" · ".join(str(n) + " " + state.lower() for state, n in counts.items()))
    print(f"\nThis worker advertises {sum(bool(e['executable']) for e in items)} protocols across {len(items)} entries.")
    print("""
The baseline contains 123 definitions. Only foundation.next.v1 is executable there.
The Wave 1 worker adds three distinct Foundation protocols. No archived ID changes meaning.
The first column sets restoration priority. A task in a wave can still be blocked.
**Ready** entries have a supported path. **Input required** entries run with the exact JSONL
file, whose digest Runtime also checks. Neither status establishes historical score parity.
**Review** means an advertised contract needs validation by Workbench.

**Adapted** indicates a distinct runnable protocol for related material. **Blocked** needs
model operations, an adapter or both. **Registered** has a manifest without a validated
Foundation runner. **Measured** preserves December 21 results from another engine.
**Reference** preserves a protocol or target. **Frozen** requires the archived runtime.
**Proposal** lacks a validated implementation. A data requirement denotes an input the
runner would need, without assuming that the data has been lost. Short hashes are provenance
hints. Use the complete catalogue for identities, sources, manifests and reference metadata.

Synthetic controls, internal samples and transfer scores cannot share a leaderboard.
The [original audit](archive/workbench/workbench-product-audit.md) and the
[updated capability register](workbench-acceptance.md) provide historical context.
Regenerate with `python3 apps/workbench/readiness.py /path/to/qlm` using the reviewed worker.

| Wave | Protocol | State | Data | Measure | Compatibility or missing operation | Validity and reference | Source or size |
|---|---|---|---|---|---|---|---|""")
    print("\n".join(rows))


if __name__ == "__main__":
    catalogue = json.loads(subprocess.check_output([sys.argv[1], "catalogue"], timeout=30))
    if catalogue["schema"] != "qlm.catalogue.v1":
        raise ValueError("Catalogue version changed")
    render(catalogue["entries"])
