"""Audit every trial before producing any cost comparison."""

import json
import statistics
import sys
from pathlib import Path


def index(file):
    rows = json.loads(Path(file).read_text())
    data = {(r["n"], r["trial"]): r for r in rows}
    assert len(data) == len(rows) == 3 * len(sizes)
    return data


if not __debug__:
    raise RuntimeError("checks must be enabled")
natural = sys.argv[1].endswith(".natural.json")
sizes = (1000,) if natural else (100, 1000, 10000, 100000)
base, native = [index(file) for file in sys.argv[1:]]
if natural:
    receipt = base[1000, 0]["predict"]["receipt"]
    assert receipt[:3] == ["72082", "294837", "20662"]
    assert receipt[-1] == "103565.27884046645"
for n in sizes:
    for name, data in (("baseline", base), ("native", native)):
        rows = [data[n, i] for i in range(3)]
        for r in rows:
            assert r["open"]["receipt"] == [str(n)]
            assert r["fit"]["receipt"] == rows[0]["fit"]["receipt"]
            assert r["predict"]["receipt"] == base[n, 0]["predict"]["receipt"]
            assert r["storage"] == rows[0]["storage"]
        assert (
            rows[0]["fit"]["receipt"]
            != (native if data is base else base)[n, 0]["fit"]["receipt"]
        )
        stats = [
            (
                round(statistics.median(r[k]["ms"] for r in rows), 2),
                round(max(r[k]["rss"] for r in rows) / 1e6, 2),
            )
            for k in ("fit", "open", "predict")
        ]
        print(n, name, rows[0]["storage"], *stats)
