"""Compare the merged tree with the PR base. Run before building PR code."""
import json
import os
from pathlib import Path
import subprocess
import sys

REGISTER = "scripts/architecture/sites.txt"
GUARDED = (
    "Cargo.toml", "Cargo.lock", "AGENTS.md", "docs/architecture/python-debt.md", "docs/architecture/principles.md",
    "python/research/", "python/bin/", "crates/qlm-python/",
    "scripts/architecture/", "docs/architecture/guardian.md", "docs/architecture/code.md",
    ".github/pull_request_template.md", ".github/workflows/constitution.yml",
    ".github/workflows/architecture.yml",
    "crates/qlm-block/tests/architecture.rs",
    "crates/qlm-block/tests/architecture_structure.rs",
)


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def review_required(base):
    paths = git("diff", "--no-renames", "--name-only", base, "HEAD").splitlines()
    if REGISTER in paths:
        old = git("show", f"{base}:{REGISTER}").splitlines()
        added = set(Path(REGISTER).read_text().splitlines()) - set(old)
        if added:
            raise SystemExit("New structural allowances forbidden\n" + "\n".join(sorted(added)))

    # Protect changes to the actual named Rust tests as well as the manifest.
    # Git includes unchanged function context even for a one-line assertion edit.
    manifest = git("show", f"{base}:scripts/architecture/invariants.py")
    for path in paths:
        if path == REGISTER:  # removals are checked against actual syntax by Rust
            continue
        if path.endswith(".py") or path.startswith(GUARDED) or (path.startswith("crates/") and
                                        ("/src/" in path or path.endswith(("Cargo.toml", "build.rs")))):
            return True
        if path.startswith("crates/qlm-block/") and path.endswith(".rs"):
            patch = git("diff", "--no-renames", "--function-context", base, "HEAD", "--", path)
            for line in patch.splitlines():
                header = line[1:].strip()
                if header.startswith("fn ") and "(" in header:
                    name = header[3:].split("(", 1)[0]
                    if name + '"' in manifest:
                        return True
    return False


def check_approval():
    pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    head = pr["head"]["sha"]
    url = f'repos/{os.environ["GITHUB_REPOSITORY"]}/pulls/{pr["number"]}/reviews'
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", url]))
    latest = {}
    for page in pages:
        for review in page:
            reviewer = review["user"]["login"]
            if (reviewer != pr["user"]["login"] and review["commit_id"] == head
                    and review["author_association"] in {"OWNER", "MEMBER", "COLLABORATOR"}
                    and review["state"] != "COMMENTED"):
                latest[reviewer] = review
    for reviewer, review in latest.items():
        if review["state"] == "APPROVED" and "QLM-ARCH" in (review["body"] or "").splitlines():
            print(f"Independent QLM-ARCH approval on {head} by {reviewer}")
            return
    raise SystemExit(f"Guardian approval required on {head}. Include QLM-ARCH on its own line and rerun this check.")


if __name__ == "__main__":
    if review_required(sys.argv[1]):
        check_approval()
