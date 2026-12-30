"""Check direct model dependencies of consumer packages. Never build or run them.

With no arguments check tracked consumer manifests. For a separate research
repository, pass its Cargo.toml. Cargo resolves aliases and workspace inheritance.
This cannot detect a wrapper, copied implementation or an undeclared sidecar.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def consumers(paths):
    # Implementation crates live directly under crates/. Nested consumers count.
    for name in paths:
        p = Path(name)
        if p.name != "Cargo.toml" or len(p.parts) == 1:
            continue
        if len(p.parts) == 3 and p.parts[0] == "crates":
            continue
        yield p


def violations(packages):
    for package in packages:
        for dep in package["dependencies"]:
            name = dep["name"].casefold().replace("_", "-")
            if name != "qlm-api" and (name in {"qlm", "knotrail"}
                                      or name.startswith(("qlm-", "knotrail-"))):
                yield f'{package["manifest_path"]}: {dep["name"]} bypasses qlm-api'


def check(path):
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--manifest-path", str(path), "--offline",
         "--no-deps", "--format-version", "1"], cwd=ROOT, timeout=30))
    selected = [pkg for pkg in data["packages"] if Path(pkg["manifest_path"]).resolve() == path]
    if path == Path(data["workspace_root"]).resolve() / "Cargo.toml":
        # A workspace root may also declare its own package.
        return list(violations(data["packages"]))
    if not selected:
        raise ValueError(f"unresolved consumer manifest {path}")
    return list(violations(selected))


if __name__ == "__main__":
    paths = [Path(arg).resolve() for arg in sys.argv[1:]]
    if not paths:
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
        paths = [ROOT / p for p in consumers(tracked.split("\0"))]
    errors = [error for path in paths for error in check(path)]
    for error in errors:
        print(error, file=sys.stderr)
    print(f"Checked {len(paths)} consumer manifests")
    sys.exit(bool(errors))
