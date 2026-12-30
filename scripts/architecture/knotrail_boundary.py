"""Check that QLM uses Knotrail as an ordinary external consumer.

Every Knotrail package must be the released crate from crates.io, required by
one exact version, with default features off and no feature that has not been
reviewed (docs/architecture.md). No manifest or Cargo configuration may redirect a source,
and no QLM crate may reach storage below the API or include Knotrail's files.
Rust's own visibility rules keep private items out of reach.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
RELEASES = "registry+https://github.com/rust-lang/crates.io-index"
STORAGE = {"rusqlite", "libsqlite3-sys", "sqlx", "sqlite", "diesel"}
# a feature joins this set in the change that records its review in docs/architecture.md; `sqlite` turns the other two on
REVIEWED_FEATURES = {"sqlite", "ordered2", "digest"}
INCLUDED = re.compile(r'(?:include(?:_str|_bytes)?!\s*[(\[{]|#!?\[\s*path\s*=)[^;\]]*knotrail', re.I)


def is_knotrail(name):
    key = name.casefold().replace("_", "-")
    return key == "knotrail" or key.startswith("knotrail-")


def in_graph(data):
    """Problems of the resolved packages and of what QLM's packages declare."""
    members = set(data["workspace_members"])
    for p in data["packages"]:
        if is_knotrail(p["name"]) and p["source"] != RELEASES:
            yield f'{p["name"]} {p["version"]} is not a crates.io release: {p["source"]}'
        if p["id"] not in members:
            continue
        for d in p["dependencies"]:
            if d["name"].casefold() in STORAGE:
                yield f'{p["name"]} depends on {d["name"]}, storage below the Knotrail API'
            if not is_knotrail(d["name"]):
                continue
            if d.get("path") or d["source"] != RELEASES:
                yield f'{p["name"]} takes {d["name"]} from {d.get("path") or d["source"]}'
            if not re.fullmatch(r"=\d+\.\d+\.\d+", d["req"]):
                yield f'{p["name"]} requires {d["name"]} {d["req"]}, not one exact version'
            if d["uses_default_features"]:
                yield f'{p["name"]} takes {d["name"]} with its default features'
            for feature in sorted(set(d["features"]) - REVIEWED_FEATURES):
                yield f'{p["name"]} enables {d["name"]}/{feature}, which has no review'
    # what the build resolves to: a feature can also come from a QLM feature or from another package
    names = {p["id"]: p["name"] for p in data["packages"] if is_knotrail(p["name"])}
    for node in data["resolve"]["nodes"]:
        if node["id"] in names:
            for feature in sorted(set(node["features"]) - REVIEWED_FEATURES):
                yield f'{names[node["id"]]} is built with {feature}, which has no review'


def in_toml(name, text):
    """A redirected source, whether or not the lockfile uses it now."""
    table = tomllib.loads(text)
    for key in ("patch", "replace", "paths"):
        if table.get(key):
            yield f"{name}: [{key}] redirects a dependency"
    for source, value in table.get("source", {}).items():
        if isinstance(value, dict) and "replace-with" in value:
            yield f"{name}: source {source} is replaced"


def in_source(name, text):
    if INCLUDED.search(text):
        yield f"{name}: includes a file of Knotrail"


def problems():
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--all-features", "--format-version", "1"],
        cwd=ROOT, timeout=300))
    yield from in_graph(data)
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
    for name in filter(None, tracked.split("\0")):
        path = ROOT / name
        if path.name == "Cargo.toml" or path.parent.name == ".cargo" and path.is_file():
            yield from in_toml(name, path.read_text())
        elif path.suffix == ".rs" and path.is_file():
            yield from in_source(name, path.read_text())


if __name__ == "__main__":
    try:
        errors = list(problems())
    except (subprocess.SubprocessError, ValueError, OSError) as error:
        sys.exit(f"Knotrail boundary unverified. Check locked dependencies and Cargo cache. {error}")
    for error in errors:
        print(error, file=sys.stderr)
    print("Knotrail boundary:", f"{len(errors)} violations" if errors else "released public API only")
    sys.exit(bool(errors))
