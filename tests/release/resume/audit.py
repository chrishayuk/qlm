"""Offline consistency check of one matched pair of open session traces."""

import json
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def identity(x):
    require(type(x) is str and bool(x.strip()), "missing logical ID")
    return x


def pin(p):
    return tuple(identity(p[k]) for k in ("use", "occurrence", "revision"))


def audit(data):
    original, rival = map(identity, data["expected_occurrences"])
    require(original != rival, "indistinguishable witnesses")
    capture = data["suspended"]
    request = identity(capture["request"])
    missing = identity(capture["missing"])
    identity(capture["scope"])
    identity(capture["history_digest"])
    identity(capture["budget_digest"])
    initial = pin(capture["pin"])
    require(initial[1] == original, "wrong capture")
    require(
        capture["available"] == [original, rival], "both payloads must be available"
    )
    require(
        capture["pending"] is True
        and capture["executions"] == []
        and capture["writes"] == [],
        "no genuine suspension",
    )
    for branch in ("cue_only", "superseded"):
        live, cold = (data[branch][key] for key in ("live", "cold"))
        require(
            identity(cold["process"]) != identity(data["save_process"]), "no restart"
        )
        require(live["process"] == data["save_process"], "missing continuous control")
        for run in (live, cold):
            require(run["restored"] == capture, "changed before trigger")
            require(run["pre_trigger_executions"] == [], "premature execution")
            require(run["pre_trigger_writes"] == [], "premature effect")
            require(run["trigger"] == missing, "wrong wake dependency")
            require(
                run["fresh_fork"]["occurrence"] == rival
                and identity(run["fresh_fork"]["request"]) != request,
                "fresh lookup inconclusive",
            )
            require(run["post_capture_queries"] == [], "requery on resume branch")
            require(run["old_pin_eligible"] is (branch == "cue_only"), "wrong validity")
            (event,) = run["executions"]
            require(
                event["request"] == request and event["scope"] == capture["scope"],
                "request changed",
            )
            require(event["other_operand"] == missing, "wrong second operand")
            used = pin(event["consumed"])
            require(used == pin(run["current_pin"]), "use is no longer current")
            payload = run["current_payload"]
            require(
                payload["occurrence"] == used[1]
                and identity(payload["field"])
                and identity(payload["revision"])
                and event["consumed_payload"] == payload,
                "wrong payload occurrence, field or revision",
            )
            if branch == "cue_only":
                require(used == initial, "lost original use")
            else:
                require(
                    used[1] == rival
                    and used[0] != initial[0]
                    and used[2] != initial[2],
                    "stale execution",
                )
            require(
                run["writes"] == [identity(event["effect"])]
                and run["downstream_effect"] == event["effect"],
                "missing downstream effect",
            )
            require(
                run["duplicate_executions"] == [] and run["duplicate_writes"] == [],
                "duplicate work",
            )
            identity(run["row_digest"])
        require(
            {k: v for k, v in live.items() if k != "process"}
            == {k: v for k, v in cold.items() if k != "process"},
            "live/cold mismatch",
        )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        audit(json.load(f))
    print("Pair internally consistent. No model qualification inferred.")
