#!/usr/bin/env python3
"""Watch a Q-LM run from outside while it is going.

Shows the run's state (running, completed, failed, cancelled), its heartbeat age (a running
run whose heartbeat is more than 3 intervals old is flagged STALE), resources, recent events
and the latest status. To cancel a run from outside: `touch RUN_DIR/cancel`.

A run directory holds `events.jsonl` (appended and flushed per event) and `status.json`
(replaced atomically). This follows both and redraws a terminal view. Standard library only,
so it runs anywhere the directory is visible (locally, over a mount, or after rsync).

    python3 qlm_watch.py RUN_DIR [--interval 2] [--once]
"""
import json, os, sys, time

d = sys.argv[1]
interval = float(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 2.0
once = "--once" in sys.argv
ev_path, st_path = os.path.join(d, "events.jsonl"), os.path.join(d, "status.json")
events, pos, start = [], 0, None


def read_events():
    global pos, start
    if not os.path.exists(ev_path):
        return
    with open(ev_path) as f:
        f.seek(pos)
        while True:
            line = f.readline()
            if not line or not line.endswith("\n"):  # a partial line: read it next time
                break
            pos = f.tell()
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("kind") == "start":
                start = e
            events.append(e)


def fmt(e):
    skip = {"t", "elapsed", "kind"}
    return f"{e.get('elapsed', 0):9.1f}s  {e.get('kind', '?'):<12} " + "  ".join(
        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.items() if k not in skip and not isinstance(v, (dict, list)))


while True:
    read_events()
    st = None
    if os.path.exists(st_path):
        try:
            st = json.load(open(st_path))
        except ValueError:
            st = None
    out = []
    if start:
        out.append("run: " + "  ".join(f"{k}={v}" for k, v in start.items() if k not in ("t", "elapsed", "kind")))
    last = events[-1] if events else None
    if last:
        age = time.time() - last.get("t", time.time())
        out.append(f"events: {len(events)}; last {age:.0f}s ago" + ("  [finished]" if last.get("kind") == "end" else ""))
    if st:
        hb = st.get("heartbeat")
        every = float(st.get("heartbeat_every", 10))
        age = time.time() - hb if hb else None
        state = st.get("state", "?")
        flag = "  ** STALE: no heartbeat for %.0fs (stalled or killed) **" % age if state == "running" and age is not None and age > 3 * every else ""
        out.append(f"state: {state}  run_id: {st.get('run_id')}  heartbeat: {age:.0f}s ago" if age is not None else f"state: {state}")
        if flag:
            out.append(flag)
        res = {k: st[k] for k in ("max_rss_gb", "cpu_seconds") if k in st}
        if res:
            out.append("resources: " + "  ".join(f"{k}={v}" for k, v in res.items()))
    if os.path.exists(os.path.join(d, "cancel")):
        out.append("cancel requested (cancel file present)")
    out.append("")
    out += [fmt(e) for e in events[-12:]]
    if st:
        out.append("")
        out.append("status: " + "  ".join(f"{k}={v}" for k, v in st.items() if k not in ("metrics", "report", "heartbeat", "heartbeat_every", "run_id", "state", "max_rss_gb", "cpu_seconds")))
        if st.get("report"):
            out.append(st["report"])
    if not once:
        sys.stdout.write("\x1b[2J\x1b[H")
    print("\n".join(out), flush=True)
    if once or (last and last.get("kind") == "end"):
        break
    time.sleep(interval)
