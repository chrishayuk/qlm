"""Run each phase in a fresh process. Darwin reports bytes, Linux KiB."""

import json, os, subprocess, sys, tempfile
from pathlib import Path

binary, dest = sys.argv[1:3]


def phase(args):
    with tempfile.TemporaryFile() as f:
        p = subprocess.Popen([binary, *args], stdout=f)
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        assert p.returncode == 0, p.returncode
        f.seek(0)
        ns, *rest = f.read().decode().split()
        return dict(
            ms=int(ns) / 1e6,
            rss=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            receipt=rest,
        )


out = []
for n in sys.argv[3:]:
    for trial in range(3):
        with tempfile.TemporaryDirectory() as d:
            db = str(Path(d) / "model.db")
            fit = phase(["fit", db, n])
            size = sum(x.stat().st_size for x in Path(d).rglob("*") if x.is_file())
            (pin,) = fit["receipt"]
            opening = phase(["open", db, n, pin])
            assert opening["receipt"] == [n]
            predict = phase(["predict", db, n, pin])
            row = dict(
                n=int(n),
                trial=trial,
                fit=fit,
                open=opening,
                predict=predict,
                storage=size,
            )
            out.append(row)
            print(
                n,
                trial,
                size,
                [round(row[p]["ms"], 2) for p in ("fit", "open", "predict")],
                flush=True,
            )
            Path(dest).write_text(json.dumps(out, indent=2) + "\n")
