from pathlib import Path as P
import hashlib
import json
import sys

if not __debug__:
    raise RuntimeError("enable assertions")

folder = P(sys.argv[1])
raw = (folder / "trace.jsonl").read_bytes()
assert raw == (folder / "cold.jsonl").read_bytes()
rows = {r["arm"]: r for r in map(json.loads, raw.splitlines())}
assert len(rows) == len(raw.splitlines()) == 13
# Compare predictions separately from local node numbers and execution costs.
predictions = {arm: case["row"] for arm, case in rows.items()}
# This particular prefix has no prediction sensitivity to the late writes.
# The binding test in committed.py exercises a different, sensitive prefix.
assert predictions["unchanged"] == predictions["unrelated"]
assert predictions["unchanged"] == predictions["partial"] == predictions["reverse_order"]
for arm, count in (("unchanged", 2), ("partial", 0), ("unrelated", 0)):
    requests = rows[arm]["states"][-1]["requests"]
    assert len(requests) == 2
    assert sum(r["effect"] is not None for r in requests) == count, arm
assert hashlib.sha256(json.dumps(predictions, sort_keys=True).encode()).hexdigest() == (
    "ee351e05cd01d4b39f2842419e71c58ea13a63bde2c21e95b6c9a6d1d264062d"
), "prediction drift from the 13 dd07aabd controls"
for arm in [
    "unchanged",
    "same_after",
    "changed_after",
    "single_same",
    "single_changed",
    "return_holder",
]:
    r = rows[arm]
    s = r["states"]
    assert s[-1] == s[-2] == s[-3]
    before = s[3]
    final = s[-1]
    assert len(final["requests"]) == 2
    assert all(len(q["archive"]) == 1 for q in before["requests"])
    for old, q in zip(before["requests"], final["requests"], strict=True):
        assert q["node"] == old["node"]
        assert q["archive"][0][0] == old["effect"]["version"]
        assert all(
            not current and not eligible for _, current, eligible in q["archive"][:-1]
        )
        assert q["archive"][-1][1:] == [True, True]
        assert all(v[-1] for v in q["effect"]["endpoints"])
        if arm.startswith("single") and q["target"] != 0:
            assert old == q
    print(
        arm,
        final["versions"] - before["versions"],
        [len(q["archive"]) for q in final["requests"]],
        r["costs"][3:-2],
        r["refused"],
    )
    if arm == "return_holder":
        if r["refused"]:
            sys.exit("Return did not restore original holder")
        assert [v[1:] for v in before["current"]] == [v[1:] for v in final["current"]]
expected = {
    "holder_changes": [1, 1],
    "both_targets_change": [1, 1],
    "split": [2, 1],
    "same_before": [1, 1],
    "same_after": [2, 2],
    "changed_after": [2, 2],
    "return_holder": [3, 3],
    "unchanged": [1, 1],
    "single_same": [2, 1],
    "single_changed": [2, 1],
    "reverse_order": [1, 1],
    "partial": [0, 0],
    "unrelated": [0, 0],
}
assert rows.keys() == expected.keys()
for name, row in rows.items():
    requests = row["states"][-1]["requests"]
    assert [len(op["archive"]) for op in requests] == expected[name], name
    for op in requests:
        if op["archive"]:
            assert op["archive"][-1][1:] == [True, True], name
            assert all(item[1:] == [False, False] for item in op["archive"][:-1]), name
            assert all(pair[-1] for pair in op["effect"]["endpoints"]), name
    assert row["refused"] is None, name
    assert row["states"][-3:] == [row["states"][-1]] * 3, name

r = rows["return_holder"]
initial, moved, restored = r["states"][3:6]
assert r["costs"][3:5] == [[6, 6], [6, 6]]
assert [s["versions"] for s in (initial, moved, restored)] == [4, 8, 12]
for a, b in [(initial, moved), (moved, restored)]:
    assert len(a["current"]) == len(b["current"]) == 2
    assert {tuple(x[1]) for x in a["current"]}.isdisjoint(
        tuple(x[1]) for x in b["current"]
    )
    assert [x[2] for x in a["current"]] == [x[2] for x in b["current"]]
    for old, new in zip(a["requests"], b["requests"], strict=True):
        assert old["node"] == new["node"]
        assert [v[0] for v in new["archive"][:-1]] == [v[0] for v in old["archive"]]
        assert all(v[1:] == [False, False] for v in new["archive"][:-1])
        assert new["archive"][-1][1:] == [True, True]
        assert all(p[-1] for p in new["effect"]["endpoints"])
print("Holder return and two independent replacements verified")
