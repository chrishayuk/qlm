"""The small native (format 3) model the self-contained Python tests run. Rust fits it: the fixture writes a tiny corpus
and a fit request (data, which Python may curate) and runs the Rust CLI's `qlm fit` on them; the tests only load the
result. No published checkpoint, no research data, and no model parameter, decision or state made in Python. Every
test that needs a model takes it from here, so there is one builder.

- fitted(folder, name): the fitted checkpoint in a new directory NAME of FOLDER; its path. It is an F1 base with an
  exact memory mixed log-linearly as its composition's only stage (the composition `qlm fit` builds). Its vocabulary
  is the corpus's words seen at least twice (WORDS, by descending count) and <unk>; END's id is their number.
- native(path, **change): the parts of that checkpoint's base, read back from its files: the dict
  qlm.block.write_sections(None, out, created, native=...) takes, for the tests of that writer.
- binary(): the qlm binary the fit runs ($QLM_BIN, else the release build under $CARGO_TARGET_DIR or target/).

A format 3 checkpoint holds no open vocabulary (spell) section and no Rust route writes one, so no fixture composes
one; the spell stage is covered by the Rust tests.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CREATED = "2026-12-19T00:00:00Z"
POLICY_KEYS = ["search", "versions", "identity", "commit", "reweight", "wake", "retention"]

# The corpus: three stories. "plum" is seen once, so its count goes to <unk>.
PARK = "the dog ran to the park .\nshe had a ball .\nthe cat sat on the mat ."
PLAY = ("the dog wanted to play with the cat , so the dog ran to the park .\nthe dog saw the big cat .\n"
        "the cat and the dog ran to the boat .")
RARE = "the plum sat on a mat .\nthe dog saw the mat ."
# the fitted vocabulary, in its order (ids 0 to 23), then END (24)
WORDS = ["the", ".", "dog", "cat", "to", "ran", "mat", "park", "a", "on", "sat", "saw", ",", "and", "ball", "big",
         "boat", "had", "play", "she", "so", "wanted", "with", "<unk>"]
# the base model's own arrays, and the config keys that are not the base's (its sections and the keys the writer sets)
BASE_ARRAYS = ("ein", "eq1", "m", "bb", "w")
NOT_BASE = ("composition", "exact_memory", "mixture", "policies", "requires")


def binary():
    """The qlm binary: $QLM_BIN, else the release build under $CARGO_TARGET_DIR (or target/)."""
    path = os.environ.get("QLM_BIN") or str(Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target") / "release" / "qlm")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no qlm binary at {path}: build it (cargo build --release -p qlm-cli) or set QLM_BIN")
    return path


def _split(work, name, first, stories):
    """One split of the population: its text, and one story id per sentence."""
    def write(file, text):
        (work / file).write_text(text)
        return hashlib.sha256(text.encode()).hexdigest()
    ids = ["\n".join([str(first + i)] * len(s.splitlines())) for i, s in enumerate(stories)]
    return {"text": name, "text_sha256": write(name, "\n".join(stories)),
            "story_ids_sha256": write(name + ".story", "\n".join(ids))}


def request(digest):
    """The fit request over the population whose manifest has sha256 DIGEST (every choice and budget declared)."""
    def source(role):
        return {"manifest": "population.json", "sha256": digest, "role": role}

    def limits(positions):
        return {"positions": positions, "values": 100000, "iterations": 200, "trials": 32, "memory": 10,
                "ftol": 1e-9, "gtol": 1e-5, "at_limit": "fail"}
    return {
        "statistics": source("statistics"), "readout": source("readout"), "heldout": source("heldout"),
        "model": {"arm": "F1", "composition": ["exact_memory"]},
        "min_count": 2,
        "embedding": {"offsets": [-2, -1, 1, 2], "alpha": 0.75, "dims": 4, "oversample": 4, "power_iters": 8,
                      "seed": 0, "max_sweeps": 64},
        "relevance": {"dq": 2, "norm_floor": 1e-12, "map_ridge_scale": 1e-3, "fit_ridge_scale": 1e-3,
                      "bands": [1, 3, 7]},
        "read": {"top": 4, "soft": 4, "attention": {"selection": "top_k", "k": 4, "temp": "1.0", "weighting": "softmax"}},
        "readout_fit": {"sentences": 100, "lam_w": 1e-3, "lam_b": 1e-3, "limits": limits(500)},
        "exact_memory": {"order": 3, "discount": 0.75, "floor": 0.01},
        # the held-out split's first two stories fit the mixture, the next two check it
        "mixture": {"floor": 1e-30, "start": [1.0, 0.0], "limits": limits(60)},
    }


def fitted(folder, name="model"):
    """Fit the model with `qlm fit` into a new directory NAME of FOLDER (its corpus and request beside it, in
    NAME.fit); its path."""
    out = Path(folder, name).resolve()
    work = out.with_name(name + ".fit")
    work.mkdir(parents=True)
    manifest = json.dumps({"statistics": _split(work, "stats.txt", 0, [PARK, PLAY, PARK, RARE, PLAY]),
                           "readout": _split(work, "read.txt", 10, [PLAY, PARK, PLAY]),
                           "heldout": _split(work, "held.txt", 20, [PARK, PLAY, PARK, PLAY])})
    (work / "population.json").write_text(manifest)
    (work / "request.json").write_text(json.dumps(request(hashlib.sha256(manifest.encode()).hexdigest())))
    run = subprocess.run([binary(), "fit", "request.json", str(out), "progress", CREATED], cwd=work,
                         capture_output=True, text=True, timeout=300)
    if run.returncode != 0:
        raise RuntimeError(f"qlm fit failed ({run.returncode}): {run.stderr.strip()}")
    vocab = (out / "vocab.txt").read_text().splitlines()
    if vocab != WORDS:
        raise RuntimeError(f"the fitted vocabulary is not the fixture's: {vocab}")
    return str(out)


def native(path, **change):
    """The parts of the base of the fitted checkpoint at PATH, read back from its files: the dict
    qlm.block.write_sections(None, out, created, native=...) takes. The values are the Rust fit's; CHANGE replaces
    parts."""
    import numpy as np
    man = json.loads(Path(path, "manifest.json").read_text())
    n = {
        "vocab": Path(path, "vocab.txt").read_text().splitlines(),
        "arrays": {k: np.load(Path(path, man["arrays"][k]["file"])) for k in BASE_ARRAYS},
        "ints": {},
        "config": {k: v for k, v in man["config"].items() if k not in NOT_BASE},
        "model_provenance": {"writer": "python/tests/native_fixture.py", "sources": []},
        "policies": dict(man["config"]["policies"]),
        "hashes": {k: man["provenance"]["hashes"][k] for k in ("engine", "population")},
    }
    n.update(change)
    return n
