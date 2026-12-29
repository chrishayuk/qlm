"""What reading a document costs, for one or more builds of the engine, and whether they predict the same.

    python3 scripts/qualify/cost.py --model CHECKPOINT --text FILE BINARY [BINARY ...]

Each process reads the first n words of FILE and predicts one word. The count is of instructions retired, which other
programs barely move, unlike a time; the cost of a one-word document (opening the model) is taken off. macOS only: the
count is what `/usr/bin/time -l` prints. Exit 1: a build predicts something other than the first one does.
"""
import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

LENGTHS = (1, 500, 1000, 2000)  # words; the first is the cost taken off the others
PROCESSES = 4
TIMEOUT = 300  # seconds for one process
MILLION = 10**6


def figure(name, report):
    """The number `/usr/bin/time -l` prints before `name`."""
    found = re.search(rf"(\d+)\s+{name}", report)
    if not found:
        raise SystemExit(f"/usr/bin/time -l printed no '{name}'")
    return int(found[1])


def read(binary, model, words, n):
    """(instructions, peak resident bytes, predicted ids) of one process that reads n words."""
    request = json.dumps({"prompt": " ".join(words[:n]), "max_tokens": 1}) + "\n"
    run = subprocess.run(["/usr/bin/time", "-l", binary, "run", model], input=request, capture_output=True, text=True,
                         timeout=TIMEOUT)
    if run.returncode:
        raise SystemExit(run.stderr)
    answer = json.loads(run.stdout.splitlines()[-1])
    if answer.get("error"):
        raise SystemExit(f"{binary}: {answer['error']}")
    return figure("instructions retired", run.stderr), figure("maximum resident set size", run.stderr), answer["ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("binaries", nargs="+")
    options = parser.parse_args()
    words = options.text.read_text().split()
    if len(words) < LENGTHS[-1]:
        raise SystemExit(f"{options.text} has {len(words)} words; {LENGTHS[-1]} are needed")
    first, same = None, True
    for binary in options.binaries:
        with concurrent.futures.ThreadPoolExecutor(PROCESSES) as pool:
            rows = list(pool.map(lambda n: read(binary, options.model, words, n), LENGTHS))
        opening, ids = rows[0][0], [row[2] for row in rows]
        first = first or ids
        same &= ids == first
        print(json.dumps({"binary": binary, "opening_million_instructions": opening // MILLION,
                          "million_instructions": {n: (row[0] - opening) // MILLION
                                                   for n, row in zip(LENGTHS[1:], rows[1:])},
                          "peak_bytes": {n: row[1] for n, row in zip(LENGTHS, rows)}, "same_predictions": ids == first}))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
