"""Helpers for Workbench's public Runtime examples. Only the CLI opens the model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess

root = Path(__file__).resolve().parents[3]
data = Path(os.environ.get("QLM_LESSON_DIR", root / "examples/data")).resolve()
worker = Path(os.environ.get("QLM_NATIVE_CLI", root / "target/release/qlm")).resolve()
bounds = ["--max-tokens", "3000000", "--max-stories", "10000", "--max-steps", "32", "--max-evidence", "32"]


class Lesson:
    def __init__(self):
        self.scratch = TemporaryDirectory(prefix="qlm-lesson-")
        self.model = Path(self.scratch.name) / "lesson.db"
        self.first = self.call("fit", self.model, "--input", data / "lesson.txt")
        assert self.first["schema"] == "qlm.runtime.v1"
        self.original = self.place(self.first)

    def place(self, receipt):
        return str(self.model) + "@" + receipt["pin"]

    def call(self, *args, stdin=""):
        job = subprocess.run([worker, *args, *bounds], input=stdin, capture_output=True, text=True, timeout=120)
        if job.returncode:
            raise RuntimeError(job.stderr[-1000:])
        return json.loads(job.stdout)["result"]

    def rpc(self, place, method, **params):
        message = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params))
        return self.call("rpc", place, stdin=message+"\n")["result"]

    def predict(self, place, prompt):
        return self.rpc(place, "model.run", prompt=prompt, steps=0, evidence_offset=0, evidence_limit=8)

    def close(self):
        self.scratch.cleanup()
