"""Repeat nine registered fits from saved revisions of their parents.

Requires the qualify archive with its corpora at their original paths, and revisions-20261230 with the parents.
"""

import json
from pathlib import Path
import subprocess
import sys

from frozen import read, require, sha

RECORDS = "native2-20261222/delivery/review322/combined/records/main"
COMPOSED = "run-20261222"
# Each fit's registered request and recorded output.
FITS = {
    **{
        key: (f"{RECORDS}/{key}.req", f"{RECORDS}/{key}.out")
        for key in ("reuse", "clause", "mixed", "additive", "regulated")
    },
    **{
        key: (f"{COMPOSED}/{run}/requests/{key}.json", f"{COMPOSED}/{run}/{key}-fit.json")
        for run, keys in (
            ("compose-006b", ("linear", "table")),
            ("copyrun", ("2-full", "7-control_b")),
        )
        for key in keys
    },
}
# The revision that each parent was published as, by the name its checkpoint had.
PARENTS = {
    "d551bac50c11cc6148c335a0dbe4ad9f513e04fd1d3abc6f7113d68b30231a45": (
        "native",
        "71959c43d768260a799585eb2d3355e0e72c2d352760ab2ec542f015b0a41bcc",
    ),
    "d6450da11689c57407bc5d064277e97d6bc1a9460e70638e81381f9ca9f10484": (
        "reuse-400",
        "855e6d3a7f8c8a86fad03b6b4455ca2f33c9bb58efba0ba14d8ab274865fd9d4",
    ),
    "e9bfe7cf4570bfcd747da047d39e915114654a847d5cd665b7b996ea6b5b5303": (
        "clause-W",
        "950d43c334d39b25a594753723041156ce27380a52095ea514998932c4e3e015",
    ),
    "6f5f0a63d68815e46c084bb4f484c303b40ac0bbc4d86ff31a5f86432ac51911": (
        "mixed",
        "f81f202e36caf8278be5a953824e5389ed14838b82ea8b5e364f93d01cd81e40",
    ),
}
CREATED = "2026-12-30T00:00:00Z"
SECONDS = 5400


def learned(output):
    """What a fit reports of the numbers it learned and how it got there."""
    require(output["progress_error"] is None, "progress")
    return json.dumps([output["result"], output["stages"]], sort_keys=True)


def main(q, binary, folder, keys):
    pins = read(Path(__file__).with_name("refits.json"))
    folder.mkdir()
    for key in keys:
        request, recorded = (q / p for p in FITS[key])
        require([sha(request), sha(recorded)] == pins[key], f"{key}: records")
        spec = read(request)
        name, revision = PARENTS[spec["parent_id"]]
        spec["parent"] = str(q / "revisions-20261230" / name / "model.qlm")
        spec["parent_id"] = revision
        asked, model = folder / f"{key}.json", folder / key
        asked.write_text(json.dumps(spec))
        fit = [binary, "fit", asked, model, folder / f"{key}.progress", CREATED]
        run = subprocess.run(fit, check=True, stdout=subprocess.PIPE, timeout=SECONDS)
        output = json.loads(run.stdout)
        (folder / f"{key}.out").write_bytes(run.stdout)
        require(output["engine"] == sha(binary), f"{key}: another binary")
        require(learned(output) == learned(read(recorded)), f"{key}: learned otherwise")
        # the fitted model answers in a process of its own
        row = json.dumps({"prompt": "Once upon a time", "max_tokens": 1}).encode()
        named = f"{model}@{output['checkpoint_id']}"
        said = subprocess.run(
            [binary, "run", named], input=row, check=True, stdout=subprocess.PIPE
        )
        require("error" not in json.loads(said.stdout.splitlines()[1]), key)
        print(key, "learned the recorded numbers", output["checkpoint_id"], flush=True)


if __name__ == "__main__":
    root, cli, out, *chosen = sys.argv[1:]
    main(Path(root), Path(cli).resolve(), Path(out), chosen or list(FITS))
