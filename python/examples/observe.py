"""Run from a checkout after installing the ordinary wheel."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import qlm

limits = dict(max_tokens=3000000, max_stories=10000, max_steps=32, max_evidence=32)
capture = dict(level="TRACE", experiment="lesson", request="1", every=1,
               max_events=100, max_bytes=262144)
lesson = Path(__file__).resolve().parents[2]/"examples/data/lesson.txt"
with TemporaryDirectory() as folder:
    db = Path(folder)/"example.db"
    pin = qlm.train(db, lesson.read_text().splitlines(), limits=limits)["result"]["pin"]
    model = qlm.load(f"{db}@{pin}", limits=limits)
    result = model.generate("Jo has a", steps=5, evidence_limit=4, capture=capture)
    print(result["result"]["continuation"])
    print(result["telemetry"]["work"])
    turn = model.chat("Jo has a", history=[], steps=5, limit=4)["result"]
    assert json.loads(turn["record"])["prediction"] == result["result"]
    reopened = qlm.load(f"{db}@{pin}", limits=limits)
    print(reopened.call("experiment.verify", **turn)["result"])
