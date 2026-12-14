"""Shared conformance cases for execution contracts, part B: limits, nested refusals and remembered results.

Written from DOMAIN-CONTRACT-DRAFT.md sections 2, 3 and 6 alone, with no engine in the loop. A verdict never depends
on an executor's step accounting: budgets are written relative to T(contract, args), the logical steps a fresh call
takes with ample limits, which every reader measures with its own executor. Bit limits are written relative to the
contract's (one less), so no bit-counting convention is assumed.

A scenario holds contracts (by label; `program` is a library name, which the reader resolves to its program id and
`calls` to contract ids), step budgets (`works`, each one budget shared by every call charged to it) and steps run in
order against one memory of remembered results.

Usage: python3 execution_contract_conformance_b.py > execution-contract-conformance-b-v1.json
"""
import json, sys

LIM = {"result_bits": "256", "store_bits": "4096", "total_steps": "16384", "work_bits": "1024"}

def c(program, bounds, calls=None, limits=None):
    return {"program": program, "inputs": [{"type": "integer", "min": lo, "max": hi} for lo, hi in bounds],
            "outputs": ["integer"], "limits": dict(limits or LIM), "calls": calls or {}}

Q = lambda: c("arithmetic.quotient", [("0", "200"), ("1", "200")])
T = lambda label, *args: [label, list(args)]
def budget(*ts, plus=0): return {"t": list(ts), "plus": str(plus)}
AMPLE = {"ample": True}

def step(call, args, work, expect, caller_bits=None):
    s = {"call": call, "args": list(args), "work": work, "expect": expect}
    if caller_bits: s["caller_bits"] = caller_bits
    return s

ok = lambda remembered, **kw: {"outcome": "success", "remembered": remembered, **kw}
ex = lambda limit: {"outcome": "exhausted", "limit": limit}

S = []
S.append({"name": "a spent limit", "rule": "section 2 exhausted; section 3 total_steps is one budget",
  "contracts": {"q": Q()}, "works": {"short": budget(T("q", "200", "7"), plus=-1), "exact": budget(T("q", "200", "7"))},
  "steps": [step("q", ["200", "7"], "short", ex("total_steps")),
            step("q", ["200", "7"], "exact", ok(False, logical="T"))]})
S.append({"name": "the same call at the limit, with and without its result remembered",
  "rule": "section 3: the original total must fit in what remains, and is then spent from it",
  "contracts": {"q": Q()}, "works": {"a": AMPLE, "exact": budget(T("q", "200", "7")), "short": budget(T("q", "200", "7"), plus=-1)},
  "steps": [step("q", ["200", "7"], "a", ok(False, logical="T")),
            step("q", ["200", "7"], "exact", ok(True, logical="T", executed="0")),
            step("q", ["200", "7"], "short", ex("total_steps"))]})
S.append({"name": "two calls whose steps fit the remaining budget only if the first is free",
  "rule": "section 3: a later call sees the budget a fresh session would have left (the second is exhausted, first remembered or not)",
  "contracts": {"q": Q()}, "works": {"warm": AMPLE, "both": budget(T("q", "200", "7"), T("q", "199", "3"), plus=-1),
                                      "both2": budget(T("q", "200", "7"), T("q", "199", "3"), plus=-1)},
  "steps": [step("q", ["200", "7"], "both", ok(False, logical="T")),
            step("q", ["199", "3"], "both", ex("total_steps")),
            step("q", ["200", "7"], "warm", ok(True)),
            step("q", ["200", "7"], "both2", ok(True, logical="T")),
            step("q", ["199", "3"], "both2", ex("total_steps"))]})
for lim in ("result_bits", "work_bits", "store_bits"):
    S.append({"name": f"a result remembered under generous limits, asked for under a stricter {lim}",
      "rule": "section 3: each bit limit it succeeded under must be no larger than the one now in force; otherwise the call is run again",
      "contracts": {"q": Q()}, "works": {"a": AMPLE, "b": AMPLE, "c": AMPLE},
      "steps": [step("q", ["200", "7"], "a", ok(False)),
                step("q", ["200", "7"], "b", ok(False, logical="T"), caller_bits={lim: str(int(LIM[lim]) - 1)}),
                step("q", ["200", "7"], "c", ok(True))]})
S.append({"name": "a remembered result asked for under a second contract",
  "rule": "section 3: remembered results are keyed by contract id and arguments, never by program alone",
  "contracts": {"q": Q(), "q2": c("arithmetic.quotient", [("0", "300"), ("1", "300")])}, "works": {"a": AMPLE, "b": AMPLE, "c": AMPLE},
  "steps": [step("q", ["200", "7"], "a", ok(False)),
            step("q2", ["200", "7"], "b", ok(False)),
            step("q", ["200", "7"], "c", ok(True))]})
S.append({"name": "a call exhausted and then repeated with a larger budget",
  "rule": "section 3: only successes are remembered",
  "contracts": {"q": Q()}, "works": {"short": budget(T("q", "200", "7"), plus=-1), "a": AMPLE},
  "steps": [step("q", ["200", "7"], "short", ex("total_steps")),
            step("q", ["200", "7"], "a", ok(False, logical="T"))]})
S.append({"name": "a refusal is not remembered and does not spend the budget of a later call",
  "rule": "section 2: outside domain is checked before the first step",
  "contracts": {"q": Q()}, "works": {"exact": budget(T("q", "200", "7"))},
  "steps": [step("q", ["201", "7"], "exact", {"outcome": "outside domain", "argument": 0, "logical": "0"}),
            step("q", ["200", "0"], "exact", {"outcome": "outside domain", "argument": 1, "logical": "0"}),
            step("q", ["200", "7"], "exact", ok(False, logical="T"))]})
# nested: josephus calls mod_add with a modulus that grows from 2 to n (section 3: the caller's record names the contract)
# josephus's operations are mod_add and predecessor (its program graph, not the library's `called` list, which
# names mod_add only): a contract's `calls` must name exactly the program's dependencies (section 1)
J = lambda inner: c("program.josephus", [("1", "32"), ("1", "32")], calls={"arithmetic.mod_add": inner, "arithmetic.predecessor": "pred"})
PRED = c("arithmetic.predecessor", [("0", "64")])
MA = lambda hi: c("arithmetic.mod_add", [("0", "64"), ("0", "64"), ("1", hi)])
S.append({"name": "one nested refusal per calling program",
  "rule": "section 3: if a nested call has no success, the outer call has the same outcome, with the path to the inner call",
  "contracts": {"pred": PRED, "wide": MA("64"), "narrow": MA("1"), "j": J("wide"), "jn": J("narrow")}, "works": {"a": AMPLE, "b": AMPLE, "c": AMPLE},
  "steps": [step("j", ["5", "3"], "a", ok(False)),
            step("jn", ["5", "3"], "b", {"outcome": "outside domain", "argument": 2, "path": "nonempty"}),
            step("jn", ["1", "3"], "c", ok(False))]})
S.append({"name": "a nested call remembered is reused by a caller under the same inner contract only",
  "rule": "section 3: keyed by contract id and arguments; logical cost is the same with or without reuse",
  "contracts": {"pred": PRED, "wide": MA("64"), "wide2": MA("63"), "j": J("wide"), "j2": J("wide2")}, "works": {"a": AMPLE, "b": AMPLE, "c": AMPLE},
  "steps": [step("j", ["6", "4"], "a", ok(False, logical="T")),
            step("j2", ["6", "4"], "b", ok(False, logical="T")),
            step("j", ["6", "4"], "c", ok(True, logical="T", executed="0"))]})

out = {"format": "execution-contract-conformance/1",
       "part": "B: limits, nested refusals and remembered results",
       "rules": "DOMAIN-CONTRACT-DRAFT.md sections 2, 3 and 6. T(label, args) is the logical steps a fresh call takes with ample limits, "
                "measured by the reader; a budget is the sum of its T terms plus `plus`, and `ample` is the contract's total_steps. "
                "One memory of remembered results per scenario; each work is one budget shared by the calls charged to it. "
                "`remembered`: the result came from memory. `logical`: \"T\" means the call's own fresh T, \"0\" nothing. "
                "`executed`: steps actually run. `path`: \"nonempty\" means the refusal came through a nested call. "
                "`caller_bits`: bit limits of the caller's own, the smaller applying.",
       "scenarios": S}
json.dump(out, sys.stdout, indent=1, sort_keys=True); print()
