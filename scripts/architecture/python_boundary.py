"""Detect known Python execution and fitting regressions without importing candidate code."""
import ast
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

DEBT = "docs/architecture/python-debt.md"
ROOTS = ("crates/", "python/bin/", "python/research/")


def sites(path, source):
    tree = ast.parse(source, filename=path)
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                aliases[a.asname or a.name] = f"{n.module}.{a.name}"

    def name(n):
        if isinstance(n, ast.Name):
            return aliases.get(n.id, n.id)
        if isinstance(n, ast.Attribute):
            return name(n.value) + "." + n.attr
        return ""

    calls = [name(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    writer = any(c.split(".")[-1] in {"write_sections", "write_native", "register_read_policy"}
                 for c in calls)
    production = writer or path.startswith("crates/") or Path(path).stem.startswith(
        ("fit_", "train_", "acquire_", "pretrain_", "midtrain_"))
    if not production:
        return Counter()
    out = Counter()
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult):
            out["matrix product"] += 1
        if not isinstance(n, ast.Call):
            continue
        callee = name(n.func)
        method = callee.split(".")[-1]
        if (callee.startswith(("scipy.optimize.", "numpy.linalg.", "sklearn.", "torch.",
                               "qlm.transitional.", "numpy.random."))
                or method in {"states", "dist", "register_read_policy", "minimize", "softmax",
                              "logsumexp", "backward", "matmul", "einsum", "dot"}
                or callee in {"numpy.log", "numpy.exp", "numpy.mean", "math.log", "math.exp"}):
            out[callee] += 1
    return out


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def ids(text):
    return set(re.findall(r"^\| (PY-\d+) \|", text, re.MULTILINE))


def removed_code(before, after):
    def operations(source):
        return Counter(ast.dump(n) for n in ast.walk(ast.parse(source))
                       if isinstance(n, (ast.Call, ast.BinOp, ast.Import, ast.ImportFrom)))
    return bool(operations(before) - operations(after))


def check(base):
    paths = git("diff", "--no-renames", "--name-only", "--diff-filter=AMT", base, "HEAD").splitlines()
    old = set(git("ls-tree", "-r", "--name-only", base).splitlines())
    errors = []
    for path in paths:
        if not path.endswith(".py") or not path.startswith(ROOTS):
            continue
        previous = git("show", f"{base}:{path}") if path in old else ""
        added = sites(path, git("show", f"HEAD:{path}")) - sites(path, previous)
        if added:
            errors.append(f"{path} adds Python model operations {dict(added)}")
    ledger = git("show", f"HEAD:{DEBT}")
    current = ids(ledger)
    if f"**{len(current)} open," not in ledger:
        errors.append("Python debt summary and open responsibility IDs disagree")
    if DEBT in old:
        prior = ids(git("show", f"{base}:{DEBT}"))
        if current - prior:
            errors.append(f"New Python debt {sorted(current - prior)}")
        if prior - current:
            # A fall in the inventory needs a deletion, then independent
            # verification that the end-to-end responsibility really moved.
            changed = git("diff", "--no-renames", "--name-only", base, "HEAD", "--", *ROOTS)
            if not any(path.endswith(".py") and path in old and
                       (path not in paths or removed_code(git("show", f"{base}:{path}"),
                                                          git("show", f"HEAD:{path}")))
                       for path in changed.splitlines()):
                errors.append("Python debt retired without a Python deletion")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    check(sys.argv[1])
