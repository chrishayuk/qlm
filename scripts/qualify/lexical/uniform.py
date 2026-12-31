"""Independently count legal events by Unicode scalar on the recorded panels."""
from collections import Counter
from hashlib import sha256
import json
from math import log2
from pathlib import Path
import sys

from replicate import panels


def census(stories):
    counts = Counter({180: len(stories)})  # One stop per story
    for story in stories:
        for scalar in story:
            counts[180] += 1
            encoded = scalar.encode()
            if len(encoded) > 1:
                counts[{224: 32, 237: 32, 240: 48, 244: 16}.get(encoded[0], 64)] += 1
                counts[64] += len(encoded) - 2
    return +counts


def verify(train, held):
    source = Path(__file__).with_name("replication.jsonl")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    intact = [r for r in rows if r["mode"] == "ladder"]
    total = Counter()
    for (start, consumed, group), row in zip(panels(train, held), intact, strict=True):
        stories = group[1000:]
        digest = sha256(json.dumps(stories, ensure_ascii=False).encode()).hexdigest()
        if (start, consumed, digest) != (row["start"], row["consumed"], row["panel"]):
            raise ValueError("panel drift")
        counts = census(stories)
        if sum(counts.values()) != row["bytes"] + row["stories"]:
            raise ValueError("event count drift")
        expected = sum(n * log2(k) for k, n in counts.items())
        if round(expected, 5) != round(row["arms"]["uniform"]["bits"], 5):
            raise ValueError("uniform accounting mismatch")
        total.update(counts)
    size = sum(r["bytes"] for r in intact)
    stops = sum(r["stories"] for r in intact)
    return dict(events_by_support=total, stops=stops, bytes=size,
                legal_bpb=sum(n * log2(k) for k, n in total.items()) / size,
                unconstrained_with_stop_bpb=(size + stops) * log2(257) / size,
                raw_without_framing_bpb=8)


if __name__ == "__main__":
    print(json.dumps(verify(*sys.argv[1:]), indent=2, sort_keys=True))
