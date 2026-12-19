"""Prepared population integrity. Only decode the bytes whose digests were checked."""
import hashlib
import json
from pathlib import Path


class PopulationError(ValueError):
    """The prepared population cannot be consumed."""


class DigestMismatch(PopulationError):
    """An input differs from the pinned manifest."""


class StoryAlignmentError(PopulationError):
    """A sentence lacks an unambiguous story assignment."""


def checked_bytes(path, digest, label):
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise PopulationError(f"cannot read {label} at {path}") from exc
    if hashlib.sha256(raw).hexdigest() != digest:
        raise DigestMismatch(f"{label} does not match its manifest")
    return raw


def pinned_manifest(directory, name, digest):
    try:
        raw = checked_bytes(Path(directory) / name, digest, name)
    except DigestMismatch as exc:
        raise DigestMismatch(f"{name} is not the cleared population {digest[:8]}") from exc
    return json.loads(raw)


def grouped(text_lines, id_lines):
    """Whole stories in file order, allowing gaps left by population exclusions."""
    if len(text_lines) != len(id_lines):
        raise StoryAlignmentError("text and story id files differ in length")
    out = []
    for line, key in zip(text_lines, id_lines, strict=True):
        if not key.isascii() or not key.isdecimal():
            raise StoryAlignmentError("invalid story ID")
        sid = int(key)
        if out and sid < out[-1][0]:
            raise StoryAlignmentError("out-of-order story IDs")
        if not out or out[-1][0] != sid:
            out.append((sid, []))
        out[-1][1].append(line)
    return out


def checked_stories(directory, entry, role):
    text = Path(directory) / entry["text"]
    raw = checked_bytes(text, entry.get("text_sha256"), f"{role} text")
    ids = checked_bytes(Path(str(text) + ".story"), entry.get("story_ids_sha256"), f"{role} story IDs")
    return grouped(raw.decode().splitlines(), ids.decode().splitlines())
