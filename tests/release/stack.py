"""Build only a scratch tree from the reviewed sibling topology. No ref updates."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def git(*args, data=None):
    return subprocess.check_output(["git", *args], text=True, input=data).strip()


def merge(left, right, base):
    result = subprocess.run(
        [
            "git",
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--merge-base=" + base,
            left,
            right,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    if not result.returncode:
        return result.stdout.strip()
    status = "docs/architecture/status.md"
    tree, *conflicts = result.stdout.split("\n\n", 1)[0].splitlines()
    if result.returncode != 1 or conflicts != [status]:
        raise RuntimeError(result.stdout)
    lines = git("show", tree + ":" + status).splitlines()
    (start,) = [i for i, line in enumerate(lines) if line.startswith("<<<<<<< ")]
    old, retained, sep, corrected, end = lines[start + 1 : start + 6]
    if not (
        old.startswith("| LI-10 |")
        and retained.startswith("| LI-11 |")
        and sep == "======="
        and corrected.startswith("| LI-10 |")
        and end.startswith(">>>>>>> ")
        and retained in git("show", "addb91ff:" + status).splitlines()
        and corrected in git("show", "29cf333c:" + status).splitlines()
    ):
        raise ValueError("unexpected loss register conflict")
    lines[start : start + 6] = [corrected, retained]
    blob = git("hash-object", "-w", "--stdin", data="\n".join(lines) + "\n")
    git("read-tree", tree)
    git("update-index", "--cacheinfo", "100644," + blob + "," + status)
    return git("write-tree")


address, deferred = [
    git("rev-parse", "--verify", "--end-of-options", arg + "^{commit}")
    for arg in sys.argv[1:]
]
with tempfile.TemporaryDirectory() as work:
    os.environ["GIT_INDEX_FILE"] = str(Path(work) / "scratch")
    current = address
    for rev in ("29cf333c", "e4a1ddd5", deferred, "2b7704b9", "b0e0c447"):
        head = git("rev-parse", rev)
        base = git("merge-base", address, head)
        expected = "42a37bc8" if rev in ("2b7704b9", "b0e0c447") else "e35cecbd"
        if base != git("rev-parse", expected):
            raise ValueError("revisit the dependency order")
        current = merge(current, head, base)
        print(head, base, current, file=sys.stderr)
    git("diff", "--check", "42a37bc8", current)
    print(current)
