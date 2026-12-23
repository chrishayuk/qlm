"""Compare captured Rust observations. Never load a model or choose an intervention."""

import argparse
import collections
from pathlib import Path
import re

REGISTER = Path(__file__).resolve().parents[2] / "docs/architecture/hidden-dependencies.tsv"
IDS = {
    f"B{group}.{number}"
    for group, size in enumerate([14, 8, 5, 6, 10], 1)
    for number in range(1, size + 1)
} - {"B1.7", "B4.3", "B5.4", "B5.8"}


def records(text):
    found = {}
    covered = set()
    for line in text.splitlines():
        if "DEPENDENCY\t" not in line:
            continue
        parts = line.split("DEPENDENCY\t", 1)[1].split("\t")
        if len(parts) != 6 or not re.fullmatch("[0-9a-f]{64}", parts[-1]):
            raise ValueError(f"invalid observation {line}")
        ids, field, *values = parts
        if not field or (ids, field) in found:
            raise ValueError(f"missing or duplicate name {ids} {field}")
        for v in values[:-1]:
            if not re.fullmatch(r"same|intermediate|downstream|both|refused\(.+\)", v):
                raise ValueError(f"invalid observation {v}")
        covered.update(ids.split(","))
        found[ids, field] = values
    if covered != IDS:
        raise ValueError(f"inventory mismatch {sorted(covered ^ IDS)}")
    return found


def compare(actual, expected):
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if changed:
        raise ValueError(f"changed, missing or unexpected probes {changed}")
    counts = collections.Counter(
        v.split("(", 1)[0] for values in actual.values() for v in values[:-1]
    )
    return f"{len(IDS)} entries, {len(actual)} probes, {sum(counts.values())} arms, {dict(counts)}"


def checked(text):
    if "test result: FAILED" in text or len(re.findall(r"^test result: ok\.", text, re.M)) < 12:
        raise ValueError("need successful output from all twelve test binaries")
    return records(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="combined cargo test --show-output log")
    parser.add_argument("--base-log", type=Path, help="same probes on the parent with the same toolchain")
    args = parser.parse_args()
    expected = records(REGISTER.read_text())
    if args.base_log:
        baseline = checked(args.base_log.read_text())
        if expected.keys() != baseline.keys():
            raise SystemExit("base probes differ from the registered population")
        expected = baseline
    print(compare(checked(args.log.read_text()), expected))
