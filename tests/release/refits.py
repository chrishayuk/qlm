"""Replay nine pinned Rust fits. Requires the custodian's original local paths."""

import json
from pathlib import Path
import subprocess
import sys

from frozen import checkpoint, read, require, sha

FIVE = ("reuse", "clause", "mixed", "additive", "regulated")
ALL = FIVE + ("linear", "table", "2-full", "7-control_b")


def paths(q, key):
    if key in FIVE:
        base = q / "native2-20261222/delivery/review322/combined/records/main"
        return [base / (key + ext) for ext in (".req", ".manifest.json", ".out")]
    base = (
        q
        / "run-20261222"
        / ("compose-006b" if key in ("linear", "table") else "copyrun")
    )
    return [
        base / "requests" / (key + ".json"),
        base / key / "manifest.json",
        base / (key + "-fit.json"),
    ]


def compare_record(manifest, output, key):
    m, o = read(manifest), read(output)
    require(
        m.pop("checkpoint_id") == o["checkpoint_id"] and o["progress_error"] is None,
        output,
    )
    provenance = m["provenance"]
    rev = provenance.pop("engine_revision")
    require(provenance["hashes"].pop("engine") == o["engine"], "engine hash")
    writer = {
        "reuse": "occurrence_read",
        "2-full": "occurrence_read",
        "7-control_b": "occurrence_read",
        "clause": "clause_read",
    }.get(key, "selected_read")
    require(provenance["sections"][writer].pop("engine_revision") == rev, writer)
    return json.dumps([m, o["result"], o["corpus"]], sort_keys=True, allow_nan=False)


def replay(q, cli, revision, dest, key, hashes):
    request, expected_manifest, expected_output = paths(q, key)
    require(
        [sha(p) for p in (request, expected_manifest, expected_output)] == hashes, key
    )
    spec = read(request)
    checkpoint(Path(spec["parent"]), spec["parent_id"])
    baseline = compare_record(expected_manifest, expected_output, key)
    if cli is None:
        print(key, "archive verified")
        return
    out = dest / (key + ".out")
    model = dest / key
    with out.open("xb") as f:
        subprocess.run(
            [
                cli,
                "fit",
                request,
                model,
                dest / (key + ".progress"),
                read(expected_manifest)["created"],
            ],
            check=True,
            stdout=f,
            timeout=5400,
        )
    m = model / "manifest.json"
    require(read(m)["provenance"]["engine_revision"] == revision, key)
    require(read(out)["engine"] == sha(cli), key)
    checkpoint(model, read(out)["checkpoint_id"])
    require(compare_record(m, out, key) == baseline, f"{key} artifact mismatch")
    print(key, "matched", flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    pins = read(Path(__file__).with_name("refits.json"))
    if len(sys.argv) == 2:
        for key in ALL:
            replay(root, None, None, None, key, pins[key])
    else:
        binary, head, folder, *keys = sys.argv[2:]
        require(keys and set(keys) <= set(ALL), "supply named frozen stages")
        Path(folder).mkdir()
        for key in keys:
            replay(root, Path(binary).resolve(), head, Path(folder), key, pins[key])
