"""Read-only DEL4-native-1 acquisition audit. Never invokes fitting."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = (
    ("esoteric/q-lm/data/ts/train.txt", 0, 20000),
    ("qlm-archive/experiments/mr-009-2026-12-12/text/new.txt", 20000, 60000),
)
GATES = (
    "transactional_writes", "versioned_relations_and_retention",
    "weighted_semantic_identity", "production_d1_d2",
    "quantity_entity_links", "explicit_resource_policy",
)


def stories(path, low, high, hashes):
    """Stream (source story id, ordered sentence tuple) with strict alignment."""
    previous = None
    lines = []
    with path.open("rb") as text, Path(str(path) + ".story").open("rb") as ids:
        for raw, key in zip(text, ids, strict=True):
            hashes[0].update(raw)
            hashes[1].update(key)
            sid = int(key)
            line = raw.decode("utf-8").strip()
            if not line or not low <= sid < high:
                raise ValueError(f"empty sentence or invalid source ID {sid}")
            if previous is not None and sid != previous:
                if sid < previous:
                    raise ValueError("out-of-order story IDs")
                yield previous, tuple(lines)
                lines = []
            previous = sid
            lines.append(line)
    if previous is None:
        raise ValueError("empty acquisition file")
    yield previous, tuple(lines)


def audit(root, position_limit=None):
    prior = set()
    result = {}
    for name, low, high in FILES:
        hashes = [hashlib.sha256(), hashlib.sha256()]
        seen = set()
        count = sentences = words = unknown = 0
        for sid, lines in stories(root / name, low, high, hashes):
            tokens = " ".join(lines).split()
            positions = len(tokens) + len(lines)
            if position_limit is not None and positions > position_limit:
                raise ValueError(
                    f"{name} story {sid} needs {positions} positions, limit {position_limit}"
                )
            digest = hashlib.sha256(" ".join(tokens).encode()).digest()
            if digest in prior:
                raise ValueError(f"cross-population duplicate at {sid}")
            seen.add(digest)
            count += 1
            sentences += len(lines)
            words += len(tokens)
            unknown += tokens.count("<unk>")
        prior.update(seen)
        result[name] = dict(source_range=[low, high], stories=count,
                            repeated_stories=count - len(seen), sentences=sentences,
                            whitespace_tokens=words, unknown_tokens=unknown,
                            text_sha256=hashes[0].hexdigest(),
                            story_ids_sha256=hashes[1].hexdigest())
    return result


def blockers(evidence, revision):
    if not isinstance(evidence, dict) or set(evidence) - set(GATES):
        raise ValueError("invalid gate inventory")
    missing = []
    for name in GATES:
        record = evidence.get(name)
        if not (isinstance(record, dict) and record.get("passed") is True
                and record.get("revision") == revision
                and isinstance(record.get("report"), str) and record["report"].strip()):
            missing.append(name)
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--position-limit", type=int, required=True,
                        help="maximum whitespace tokens plus one marker per sentence per story")
    args = parser.parse_args()
    import subprocess
    revision = subprocess.check_output(
        ["git", "-C", args.engine, "rev-parse", "HEAD"], text=True, timeout=5
    ).strip()
    try:
        actual = audit(args.source_root, args.position_limit)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if actual != json.loads((HERE / "population.json").read_text()):
        raise SystemExit("Acquisition manifest mismatch")
    missing = blockers(json.loads(args.evidence.read_text()) if args.evidence else {}, revision)
    print(json.dumps(dict(engine=revision, acquisition="matched", missing=missing,
                          position_limit=args.position_limit,
                          fit_started=False), indent=2))
    raise SystemExit(2 if missing else 0)
