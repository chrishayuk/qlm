"""Read-only release audit. Run from the QLM root with the open research archive mounted."""
import hashlib
import json
from pathlib import Path

maths = Path("../qlm-maths/maths/007")
engine = Path("qualify/engine-archive-322/db67")


def check(ok, label):
    if not ok:
        raise SystemExit("FAIL " + label)


def verified(path, expected):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, path.name)
    return raw


def key(prompt):
    normalized = " ".join(prompt.casefold().split())
    check(bool(normalized), "empty input")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


doc = json.loads(verified(maths / "exposure.json",
    "4d693e949ead75676aad0907efd10db137bd8ff2d67e9d17eb3b75b284cd0dc7"))
for path, fingerprint in doc["protocols"].items():
    verified(maths / path, fingerprint)
sources = {}
history = set()
total = 0
for path, item in doc["open_only"].items():
    data = json.loads(verified(maths / path, item["sha256"]))
    keys = [key(row["prompt"]) for row in data]
    check(len(keys) == item["rows"] and len(set(keys)) == item["unique"], path)
    total += len(keys)
    for h in keys:
        sources.setdefault(h, set()).add(path)
    if path == "witnesses/cases.json":
        history = {h for h, x in zip(keys, data) if x["q"] == 1 and x["k"] == x["l"]}
check(total == 6098 and len(history) == 32, "base coverage")
base = verified(maths / "exposure.tsv",
    "3caefcb7b14d16e125acc99eff22b5c838ca16c2759bf08e4fe3463e2c852f5a")
check(base.decode().splitlines() == ["\t".join([h] + sorted(sources[h])) for h in sorted(sources)],
      "base index")
seen = set(sources)
check(len(seen) == 5962 and history <= seen, "history")
log = verified(engine / "address-open.log",
    "aa2d87e0e34bcdd7acb0326a76bea8f865e5e7aa86b88c88b0ecc01f4cefdc2e")
extra = {key(line.split(" detach ")[0]) for line in log.decode().splitlines() if " detach " in line}
handoff = verified(engine / "handoff.tsv",
    "d173ddc4c239827c28b52d697d78bbbf0aa5d7c9a089d907bb584557654ba8aa")
extension = {key(line.split("\t")[0]) for line in handoff.decode().splitlines()[1:9]}
for filename, digest, expected, count in (
    ("engine-extra.tsv","217b3959531c115569d39fea140b17b1d5e27bfd31c5631a138b09d3a21c6d40",extra,4),
    ("handoff-extra.tsv","c45786a13e7b2e95a11e1480e66569aeda1f95d8590dde473cf925ff0f64571d",extension,8),
):
    rows = verified(maths / filename, digest).decode().splitlines()
    keys = {row.split("\t")[0] for row in rows}
    check(len(rows) == len(keys) == count and keys == expected and not seen & keys, filename)
    seen.update(keys)
check(len(seen) == 5974, "union")
print("PASS 6098 base rows, 5962 distinct including 32 history controls, plus 4 and 8, union 5974")
