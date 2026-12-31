"""Enforce workspace ownership, including renamed, target and optional dependencies."""
import json
import subprocess
import sys

def errors(data):
    allowed = {
        "qlm-lexical": {"knotrail", "knotrail-learn"},
        "qlm-foundation": {"qlm-lexical", "knotrail", "knotrail-learn"},
        "qlm-api": {"qlm-foundation"},
        "qlm-cli": {"qlm-api", "qlm-server"},
        "qlm-server": {"qlm-api"},
        "qlm-python": {"qlm-api"},
    }
    packages = [p for p in data["packages"] if p["id"] in data["workspace_members"]]
    if {p["name"] for p in packages} != set(allowed):
        yield "unexpected workspace membership"
    for p in packages:
        deps = {d["name"] for d in p["dependencies"] if d["name"].startswith(("qlm-", "knotrail")) or d.get("path")}
        invalid = deps - allowed.get(p["name"], set())
        if invalid:
            yield f'{p["name"]} bypasses public boundary via {sorted(invalid)}'

if __name__ == "__main__":
    data = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]))
    problems = list(errors(data))
    for enabled in (False, True):
        flags = ["--features", "foundation2"] if enabled else []
        tree = subprocess.check_output(
            ["cargo", "tree", "--locked", "-p", "qlm-api", "-e", "normal",
             "--prefix", "none", *flags], text=True)
        if any(line.startswith("qlm-lexical ") for line in tree.splitlines()) != enabled:
            problems.append("qlm-lexical must be reachable only with the foundation2 opt-in")
    if problems:
        sys.exit("\n".join(problems))
