"""Check the Cargo graph for unsupported model access. No consumer code is run.

Resolve offline from the lockfile and include all features and target platforms.
Stop only at the reviewed checkout's facade. This check cannot establish who
computed a prediction. Evidence for computational authority is a separate gate.
"""
from collections import deque
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FACADE = ROOT / "crates/qlm-api/Cargo.toml"


def consumers(paths):
    # Implementation crates live directly under crates/. Nested consumers count.
    for name in paths:
        p = Path(name)
        if p.name != "Cargo.toml" or len(p.parts) == 1:
            continue
        if len(p.parts) == 3 and p.parts[0] == "crates":
            continue
        yield p


def restricted(name):
    key = name.casefold().replace("_", "-")
    return key in {"qlm", "knotrail"} or key.startswith(("qlm-", "knotrail-"))


def violations(data, path):
    packages = {p["id"]: p for p in data["packages"]}
    edges = {n["id"]: n["dependencies"] for n in data["resolve"]["nodes"]}
    if path == Path(data["workspace_root"]).resolve() / "Cargo.toml":
        starts = data["workspace_members"]
    else:
        starts = [k for k, p in packages.items() if Path(p["manifest_path"]).resolve() == path]
    if not starts:
        raise ValueError(f"unresolved consumer manifest {path}")

    queue = deque((key, ()) for key in sorted(starts))
    visited = set()
    while queue:
        key, chain = queue.popleft()
        if key in visited:
            continue
        visited.add(key)
        pkg = packages[key]
        name = pkg["name"]
        if name == "qlm-api" and Path(pkg["manifest_path"]).resolve() == FACADE:
            # Never mark the implementation closure as allowed. An alternate
            # path to the very same package ID must still be reported.
            continue
        chain += (name,)
        if restricted(name):
            yield f'{path}: {" -> ".join(chain)} bypasses the reviewed qlm-api'
            continue
        children = edges[key]
        for child in sorted(children):
            queue.append((child, chain))
        # Cargo may omit optional dependencies of a wrapper from its resolve
        # graph. Retain direct declaration checks on every reachable package.
        resolved = {packages[c]["name"] for c in children}
        for dep in pkg["dependencies"]:
            if restricted(dep["name"]) and dep["name"] not in resolved:
                if dep["name"] == "qlm-api" and dep.get("path") and (
                        Path(dep["path"]).resolve() / "Cargo.toml" == FACADE):
                    continue
                yield f'{path}: {" -> ".join(chain)} declares unverified {dep["name"]}'


def check(path):
    path = path.resolve()
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--manifest-path", str(path), "--frozen",
         "--all-features", "--format-version", "1"], cwd=ROOT, timeout=30))
    return list(violations(data, path))


if __name__ == "__main__":
    paths = [Path(arg).resolve() for arg in sys.argv[1:]]
    if not paths:
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
        paths = [ROOT / p for p in consumers(tracked.split("\0"))]
    try:
        errors = [error for path in paths for error in check(path)]
    except (subprocess.SubprocessError, ValueError, OSError) as error:
        sys.exit(f"Interface integrity unverified. Check locked dependencies and Cargo cache. {error}")
    for error in errors:
        print(error, file=sys.stderr)
    print(f"Checked {len(paths)} consumer manifests. Computational authority requires separate review.")
    sys.exit(bool(errors))
