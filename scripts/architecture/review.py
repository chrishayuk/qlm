"""Compare the merged tree with the PR base. Run before building PR code."""
import json
import os
from pathlib import Path
import subprocess
import sys

REGISTER = "scripts/architecture/sites.txt"
GUARDED = (
    ".cargo/", "Cargo.toml", "Cargo.lock", "AGENTS.md", "docs/architecture/python-debt.md", "docs/architecture/principles.md",
    "python/research/", "python/bin/", "crates/qlm-python/",
    "scripts/architecture/", "docs/architecture/guardian.md", "docs/architecture/code.md",
    ".github/pull_request_template.md", ".github/workflows/",
    "crates/qlm-cli/tests/", "crates/qlm-block/tests/dependence/",
    "crates/qlm-block/tests/compose_numeric.rs", "crates/qlm-block/tests/compose_sections.rs",
    "crates/qlm-block/tests/cases/graph_edit.rs", "crates/qlm-block/tests/cases/d2_reuse.rs",
    "docs/architecture/engine-requirements.md", "apps/", "bench/", "benchmarks/", "research/", "training/", "tools/",
    "crates/qlm-synth/tests/acquire.rs", "crates/qlm-block/tests/exact_memory_read.rs",
    "crates/qlm-block/tests/checkpoint_capabilities.rs", "crates/qlm-block/tests/exact_mix.rs",
    "crates/qlm-block/tests/architecture.rs",
    "crates/qlm-block/tests/architecture_structure.rs",
)


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def review_required(base):
    paths = git("diff", "--no-renames", "--name-only", "-z", base, "HEAD").split("\0")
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
        if path.endswith("/Cargo.toml") or (path.endswith(".rs") and not path.startswith("crates/")):
            return True
        if path == "Makefile" or path.endswith(".py") or path.startswith(GUARDED) or (path.startswith("crates/") and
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


def entries(url):
    pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", url]))
    return [entry for page in pages for entry in page]


def check_approval():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr = event["pull_request"]
    head = pr["head"]["sha"]
    repo = os.environ["GITHUB_REPOSITORY"]
    owner = event["repository"]["owner"]
    # GitHub cannot approve its author's PR. For a personal repository only,
    # accept an explicit decision from that same owner on this exact revision.
    if owner["type"] == "User" and pr["user"]["id"] == owner["id"]:
        url = f'repos/{repo}/issues/{pr["number"]}/comments'
        approve = f"QLM-ARCH APPROVE {head}"
        block = f"QLM-ARCH BLOCK {head}"
        decision = None
        for comment in sorted(entries(url), key=lambda c: (c["created_at"], c["id"])):
            if comment["created_at"] != comment["updated_at"]:
                continue
            if (comment.get("user") or {}).get("id") != owner["id"]:
                continue
            body = (comment.get("body") or "").strip()
            if body in (approve, block):
                decision = body
        if decision == block:
            raise SystemExit(f"Owner blocked {head}")
        if decision == approve:
            print(f"Solo owner decision on {head} by {owner['login']}")
            return
        print(f"Owner may comment exactly {approve} and rerun this check.")

    url = f'repos/{repo}/pulls/{pr["number"]}/reviews'
    latest = {}
    for review in entries(url):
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
