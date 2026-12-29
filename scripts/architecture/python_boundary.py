"""Detect known Python execution and fitting regressions without importing candidate code."""
import ast
from collections import Counter
from functools import lru_cache
import re
import subprocess
import sys

DEBT = "docs/architecture/python-debt.md"
# Reference-only locations. A writer or policy registration still triggers review.
FIXTURES = ("crates/qlm-block/tests/fixtures/", "crates/qlm-alu/tests/fixtures/",
            "crates/qlm-program/tests/fixtures/", "python/tests/")
NATIVE = "python/research/del4_native_1/"
REFERENCES = {NATIVE + name for name in ("control_x.py", "test_fit_n0a_x.py")}
# For each responsibility require removal of the named implementation on its owning path.
# The independent reviewer checks replacement, call sites and cross-branch lineage.
BASE = NATIVE + "fit_n0a.py"
EXACT = NATIVE + "fit_n0a_x.py"
RETIRE = {
    "PY-01": [(BASE, "vocabulary"), (BASE, "encode")],
    "PY-02": [(EXACT, "take_positions")],
    "PY-03": [(BASE, "states"), (EXACT, "states")],
    "PY-04": [(BASE, "fit_readout")],
    "PY-05": [(EXACT, "tables")],
    "PY-06": [(EXACT, "objective"), (EXACT, "fit_mixture")],
    "PY-07": [(BASE, "write_sections"), (EXACT, "write_sections")],
    "PY-08": [("crates/qlm-python/python/qlm/session.py", "register_read_policy")],
}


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
    if not writer and (path.startswith(FIXTURES) or path in REFERENCES):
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
                               "mlx.", "jax.", "autograd.",
                               "qlm.block.SpellVocab",  # an open vocabulary comes from a checkpoint
                               "numpy.random."))
                or method in {"states", "dist", "register_read_policy", "minimize", "softmax",
                              "logsumexp", "backward", "matmul", "einsum", "dot"}
                or callee in {"numpy.logaddexp", "numpy.log", "numpy.exp", "numpy.mean", "math.log", "math.exp"}):
            out[callee] += 1
    return out


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def ids(text):
    return set(re.findall(r"^\| (PY-\d+) \|", text, re.MULTILINE))


def implements(source, symbol):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == symbol:
                return True
            if isinstance(node.func, ast.Name) and node.func.id == symbol:
                return True
    return False


# #246/#249 landed the Rust replacements with their supported drivers.
# Their old driver bodies were never on main. A later ledger-only retirement
# must prove continuity of the specific integrated path on both sides.
READOUT = (BASE, "native_readout", "native", "readout")
MIXTURE = (EXACT, "native_mixture", "native", "mixture")
CORPUS = (BASE, "readout_corpus", "corpus", "readout")
EXACT_CORPUS = (EXACT, "exact_corpus", "corpus", "exact")
INTEGRATED = {
    "PY-01": [CORPUS, EXACT_CORPUS],
    "PY-02": [CORPUS, EXACT_CORPUS],
    "PY-03": [READOUT, MIXTURE],
    "PY-04": [READOUT],
    "PY-05": [MIXTURE],
    "PY-06": [MIXTURE],
}


def integrated(item, before, after):
    # These syntax witnesses do not establish lineage or Delivery acceptance.
    # Both remain independent guardian checks under python-debt.md.
    for path, binding, module, entry in INTEGRATED[item]:
        source = before(path)
        bridge = "crates/qlm-python/src/native_fit.rs"
        rust = f"crates/qlm-block/src/fit/{module}.rs"
        if any(before(p) != after(p) for p in (path, bridge, rust)):
            return False
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                if any(set(n.split(".")) & {"story_files", "integrity"} for n in names):
                    return False
        if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr == binding and isinstance(n.func.value, ast.Name)
                   and n.func.value.id == "learn" for n in ast.walk(tree)):
            return False
        if (f"fn {binding}(" not in before(bridge)
                or f"{module}::{entry}(" not in before(bridge)
                or f"pub fn {entry}(" not in before(rust)):
            return False
    return True


def retirement_errors(retired, before, after):
    before, after = lru_cache(None)(before), lru_cache(None)(after)
    for item in sorted(retired):
        if item not in RETIRE:
            yield f"{item} has no registered deletion evidence"
            continue
        sites = RETIRE[item]
        if item in INTEGRATED and not any(implements(before(p), s) for p, s in sites):
            if not integrated(item, before, after):
                yield f"{item} missing unchanged integrated replacement"
            continue
        for path, symbol in sites:
            if not implements(before(path), symbol) or implements(after(path), symbol):
                yield f"{item} requires deletion of {path} {symbol}"


def check(base):
    paths = git("diff", "--no-renames", "--name-only", "--diff-filter=AMT", "-z", base, "HEAD").split("\0")
    old = set(git("ls-tree", "-r", "--name-only", "-z", base).split("\0"))
    errors = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        previous = git("show", f"{base}:{path}") if path in old else ""
        added = sites(path, git("show", f"HEAD:{path}")) - sites(path, previous)
        if added:
            errors.append(f"{path} adds Python model operations {dict(added)}")
    ledger = git("show", f"HEAD:{DEBT}")
    current = ids(ledger)
    summary = re.search(r"\b(\d+) open,\s*(\d+) retired\b", ledger)
    if not summary or tuple(map(int, summary.groups())) != (len(current), len(RETIRE) - len(current)):
        errors.append("Python debt summary and open responsibility IDs disagree")
    if DEBT in old:
        prior = ids(git("show", f"{base}:{DEBT}"))
        if current - prior:
            errors.append(f"New Python debt {sorted(current - prior)}")
        if prior - current:
            head = set(git("ls-tree", "-r", "--name-only", "-z", "HEAD").split("\0"))
            errors.extend(retirement_errors(prior - current,
                          lambda p: git("show", f"{base}:{p}") if p in old else "",
                          lambda p: git("show", f"HEAD:{p}") if p in head else ""))
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    check(sys.argv[1])
