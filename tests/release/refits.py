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
# Each fit's registered request, its recorded output, and the manifest of the checkpoint it then wrote.
FITS = {
    **{
        key: (f"{RECORDS}/{key}.req", f"{RECORDS}/{key}.out", f"{RECORDS}/{key}.manifest.json")
        for key in ("reuse", "clause", "mixed", "additive", "regulated")
    },
    **{
        key: (
            f"{COMPOSED}/{run}/requests/{key}.json",
            f"{COMPOSED}/{run}/{key}-fit.json",
            f"{COMPOSED}/{run}/{key}/manifest.json",
        )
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


# The parts of a manifest's settings that a fit writes or carries over.
SETTINGS = ("exact_memory", "mixture", "occurrence_read", "clause_read", "selected_read")


def learned(output, spec):
    """What a fit reports of the numbers it learned, how it got there, and what it read."""
    require(output["progress_error"] is None, "progress")
    corpus = dict(output["corpus"])
    # the parent is asked for by another name than when the fit was recorded
    for key in ("parent", "parent_id"):
        if key in corpus:
            require(corpus.pop(key) == spec[key], key)
    return json.dumps([output["result"], output["stages"], corpus], sort_keys=True)


def numbers(value):
    """Manifests wrote real numbers as decimal strings."""
    if isinstance(value, dict):
        return {k: numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [numbers(v) for v in value]
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def recorded_parts(manifest):
    """What the program parts.rs prints of a revision, from the manifest of the checkpoint."""
    config = manifest["config"]
    settings = {k: config[k] for k in SETTINGS if k in config}
    settings["stages"] = config["composition"]["stages"]
    return {
        "vocab": manifest["vocab"]["sha256"],
        "arrays": {name: a["sha256"] for name, a in manifest["arrays"].items()},
        "settings": settings,
    }


def ran(command, **more):
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, **more).stdout


def main(q, binary, folder, keys):
    pins = read(Path(__file__).with_name("refits.json"))
    folder.mkdir()
    ran(["bash", Path(__file__).with_name("compile.sh"), "parts", folder])
    for key in keys:
        request, recorded, manifest = (q / p for p in FITS[key])
        require(
            [sha(p) for p in (request, recorded, manifest)] == pins[key],
            f"{key}: records",
        )
        spec = read(request)
        want = learned(read(recorded), spec)
        name, revision = PARENTS[spec["parent_id"]]
        spec["parent"] = str(q / "revisions-20261230" / name / "model.qlm")
        spec["parent_id"] = revision
        asked, model = folder / f"{key}.json", folder / key
        asked.write_text(json.dumps(spec))
        fit = [binary, "fit", asked, model, folder / f"{key}.progress", CREATED]
        said = ran(fit, timeout=SECONDS)
        (folder / f"{key}.out").write_bytes(said)
        output = json.loads(said)
        require(output["engine"] == sha(binary), f"{key}: another binary")
        require(learned(output, spec) == want, f"{key}: learned otherwise")
        # the saved model, opened in processes of their own: every array and setting is the recorded one, and it answers
        named = f"{model}@{output['checkpoint_id']}"
        saved = json.loads(ran([folder / "parts", named]))
        parts = recorded_parts(read(manifest))
        for part, held in parts.items():
            require(numbers(saved[part]) == numbers(held), f"{key}: another {part}")
        row = json.dumps({"prompt": "Once upon a time", "max_tokens": 1}).encode()
        answer = ran([binary, "run", named], input=row).splitlines()[1]
        require("error" not in json.loads(answer), key)
        counted = f"{len(parts['arrays'])} arrays, {len(parts['settings'])} settings"
        print(key, "is the recorded model:", counted, output["checkpoint_id"], flush=True)


if __name__ == "__main__":
    root, cli, out, *chosen = sys.argv[1:]
    main(Path(root), Path(cli).resolve(), Path(out), chosen or list(FITS))
