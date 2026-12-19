"""DEL4-native-0 population Amendment 1: drop whole readout stories that contain an excluded run.

The excluded runs (masked 13-token runs, one per line, space-separated) come from the
independent overlap check, not from this script. Tokenisation is the audit's own `toks`,
taken from overlap.py after its sha256 is verified: one implementation, not a copy.

Whole stories are dropped, never single sentences, so every kept story is intact and in
its original order. The original slice and manifest are kept unchanged. Never invokes fitting.

    python3 -B amend_a1.py POPULATION_DIR OVERLAP_PY RUNS_FILE
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

OVERLAP_SHA256 = "907fa1fdabab28634ed1f9cdbfc9fb67538be4358622947a3f89b65a3f40e2bd"
# Later audits whose tokeniser lines are byte-identical to the A1 audit's (checked in audit_tokeniser).
AUDITED_OVERLAP = {OVERLAP_SHA256: "native-0 A1 audit",
                   "a8477f3400370f894c683cd9acef55a61669615314e2d57961302a849c71e6f9": "heldout-x1 audit"}
TOKENISER_LINES = re.compile(r"^(NUM|NAMES|W) = |^def toks\(")
RUN_LENGTH = 13
SOURCE, AMENDED = "readout", "readout-a1"
MANIFEST, AMENDED_MANIFEST = "population-native-0.json", "population-native-0-a1.json"


def audit_tokeniser(overlap_py, expected=None):
    """The audit's toks(), executed from its own verified source lines (imports re only)."""
    raw = Path(overlap_py).read_bytes()
    if hashlib.sha256(raw).hexdigest() not in ({expected} if expected else AUDITED_OVERLAP):
        raise ValueError(f"{overlap_py} is not the audited overlap.py")
    lines = [line for line in raw.decode().splitlines() if TOKENISER_LINES.match(line)]
    if len(lines) != 4:
        raise ValueError(f"expected the 4 tokeniser definitions, found {len(lines)}")
    scope = {"re": re}
    exec("\n".join(lines), scope)  # noqa: S102 - hash-verified audit source
    return scope["toks"]


def read_runs(path):
    runs = set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        run = tuple(line.split())
        if len(run) != RUN_LENGTH:
            raise ValueError(f"run {number} has {len(run)} tokens, expected {RUN_LENGTH}")
        runs.add(run)
    if not runs:
        raise ValueError("no excluded runs")
    return runs


def grouped(text_lines, id_lines):
    """[(story id, [sentence lines])] in file order; story ids must be non-decreasing."""
    if len(text_lines) != len(id_lines):
        raise ValueError("text and story id files differ in length")
    out = []
    for line, sid in zip(text_lines, map(int, id_lines)):
        if out and sid < out[-1][0]:
            raise ValueError("out-of-order story IDs")
        if not out or out[-1][0] != sid:
            out.append((sid, []))
        out[-1][1].append(line)
    return out


def contains(sentence, runs, toks):
    t = toks(sentence)
    return any(tuple(t[i:i + RUN_LENGTH]) in runs for i in range(len(t) - RUN_LENGTH + 1))


def amend(population_dir, toks, runs, source=SOURCE, amended_name=AMENDED, manifest_name=MANIFEST,
          amended_manifest=AMENDED_MANIFEST, label="A1"):
    d = Path(population_dir)
    manifest_raw = (d / manifest_name).read_bytes()
    manifest = json.loads(manifest_raw)
    entry = manifest[source]
    text_raw = (d / entry["text"]).read_bytes()
    if hashlib.sha256(text_raw).hexdigest() != entry["text_sha256"]:
        raise ValueError(f"{source} text does not match its manifest")
    stories = grouped(text_raw.decode().splitlines(),
                      (d / (entry["text"] + ".story")).read_text().splitlines())
    kept, dropped, hit_runs = [], [], set()
    for sid, lines in stories:
        hits = [s for s in lines if contains(s, runs, toks)]
        (dropped if hits else kept).append((sid, lines))
        for s in hits:
            t = toks(s)
            hit_runs.update(r for r in (tuple(t[i:i + RUN_LENGTH])
                                         for i in range(len(t) - RUN_LENGTH + 1)) if r in runs)
    text = "".join(f"{s}\n" for _, lines in kept for s in lines).encode()
    ids = "".join(f"{sid}\n" for sid, lines in kept for _ in lines).encode()
    name = amended_name + ".txt"
    with (d / name).open("xb") as f:
        f.write(text)
    with (d / (name + ".story")).open("xb") as f:
        f.write(ids)
    words = sum(len(s.split()) for _, lines in kept for s in lines)
    amended = dict(manifest)
    amended[source] = dict(
        entry, text=name, text_sha256=hashlib.sha256(text).hexdigest(),
        story_ids_sha256=hashlib.sha256(ids).hexdigest(), stories=len(kept),
        sentences=sum(len(lines) for _, lines in kept), whitespace_tokens=words,
        unknown_tokens=sum(s.split().count("<unk>") for _, lines in kept for s in lines),
        first_id=kept[0][0], last_id=kept[-1][0],
        amendment=dict(
            name=label, unit="whole story", base_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
            base_text_sha256=entry["text_sha256"], excluded_runs=len(runs),
            excluded_runs_found=len(hit_runs), dropped_stories=len(dropped),
            dropped_sentences=sum(len(lines) for _, lines in dropped),
            dropped_story_ids=[sid for sid, _ in dropped]))
    body = json.dumps(amended, indent=2, sort_keys=True) + "\n"
    with (d / amended_manifest).open("x") as f:
        f.write(body)
    return amended[source], hashlib.sha256(body.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population_dir", type=Path)
    parser.add_argument("overlap_py", type=Path)
    parser.add_argument("runs_file", type=Path)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--amended", default=AMENDED)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--amended-manifest", default=AMENDED_MANIFEST)
    parser.add_argument("--label", default="A1")
    args = parser.parse_args()
    entry, digest = amend(args.population_dir, audit_tokeniser(args.overlap_py), read_runs(args.runs_file),
                          args.source, args.amended, args.manifest, args.amended_manifest, args.label)
    summary = {k: v for k, v in entry["amendment"].items() if k != "dropped_story_ids"}
    print(json.dumps(dict(manifest_sha256=digest, text_sha256=entry["text_sha256"],
                          stories=entry["stories"], fit_started=False, **summary), indent=2))
