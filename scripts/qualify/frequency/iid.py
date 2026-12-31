"""Synthetic frequency controls for a public CLI. Write into a fresh scratch directory."""

from pathlib import Path
import random
import sys
import json
import subprocess
import concurrent.futures


def dataset(key):
    kind, seed = key
    r = random.Random(11800 + seed)
    vocab = [f"x{i}" for i in range(16)]
    weights = [1 if kind == "flat" else 1 / (i + 1) for i in range(16)]
    docs = [r.choices(vocab, weights, k=64) for _ in range(100)]
    if kind == "runs":
        docs = list(map(sorted, docs))
    return "\n".join(" ".join(x) for x in docs) + "\n"


def check(key):
    path = directory / ("-".join(map(str, key)))
    path.write_text(dataset(key))
    res = subprocess.run(
        [
            exe,
            "fit",
            str(path) + ".db",
            "--input",
            path,
            "--max-stories",
            "100",
            "--max-tokens",
            "10000",
            "--max-steps",
            "0",
            "--max-evidence",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if res.returncode != 0:
        assert "no qualified first address" in res.stderr, res.stderr[:400]
        return [*key, None, 0]
    p = json.loads(res.stdout)["result"]["learner"]["policy"]
    return [*key, p["first"]["op"], sum(r["active"] for r in p["rules"])]


exe, directory = sys.argv[1:]
directory = Path(directory)
directory.mkdir()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for result in pool.map(
        check, [(k, s) for k in ["flat", "zipf", "runs"] for s in range(8)]
    ):
        print(*result, flush=True)
