"""DEL4-native-0 population: whole-story slices of the native-1 acquisition files.

Read-only on the sources. Writes each slice (text and .story ids) to a NEW output
directory, with a manifest of their hashes and counts. Never invokes fitting.

    python3 -B population0.py SOURCE_ROOT OUT_DIR
"""
import argparse
import hashlib
import json
from pathlib import Path

from preflight import FILES, stories

# (source file as in preflight.FILES, role, half-open source-ID range)
SLICES = (
    (FILES[0][0], "statistics", 0, 5000),
    (FILES[1][0], "readout", 20000, 30000),
)


def write_slice(root, name, low, high, out):
    """Copy the stories with low <= id < high, in order, to out; return their manifest."""
    full = {f: (a, b) for f, a, b in FILES}
    if name not in full or not (full[name][0] <= low < high <= full[name][1]):
        raise ValueError(f"slice {name} [{low}, {high}) is outside its acquisition range")
    text_h, ids_h = hashlib.sha256(), hashlib.sha256()
    source_h = [hashlib.sha256(), hashlib.sha256()]
    count = sentences = words = unknown = 0
    first = last = None
    text_path, ids_path = out.with_suffix(".txt"), out.with_suffix(".txt.story")
    with text_path.open("xb") as text, ids_path.open("xb") as ids:
        for sid, lines in stories(root / name, *full[name], source_h):
            if not low <= sid < high:
                continue
            first = sid if first is None else first
            last = sid
            for line in lines:
                raw, key = (line + "\n").encode(), f"{sid}\n".encode()
                text.write(raw)
                ids.write(key)
                text_h.update(raw)
                ids_h.update(key)
            tokens = " ".join(lines).split()
            count += 1
            sentences += len(lines)
            words += len(tokens)
            unknown += tokens.count("<unk>")
    if count == 0:
        raise ValueError(f"slice {name} [{low}, {high}) is empty")
    return dict(source=name, source_text_sha256=source_h[0].hexdigest(),
                source_range=[low, high], first_id=first, last_id=last, stories=count,
                sentences=sentences, whitespace_tokens=words, unknown_tokens=unknown,
                text=text_path.name, text_sha256=text_h.hexdigest(),
                story_ids_sha256=ids_h.hexdigest())


def build(root, out_dir):
    out_dir.mkdir(parents=False, exist_ok=False)
    manifest = {role: write_slice(root, name, low, high, out_dir / role)
                for name, role, low, high in SLICES}
    body = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out_dir / "population-native-0.json").write_text(body)
    return manifest, hashlib.sha256(body.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    manifest, digest = build(args.source_root, args.out_dir)
    print(json.dumps(dict(population_sha256=digest, fit_started=False, **manifest), indent=2))
