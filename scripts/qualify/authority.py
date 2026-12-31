"""Compare two independent panels.py outputs using each revision's public CLI."""
import json
from pathlib import Path
import subprocess
import sys

if len(sys.argv) != 6 or not __debug__:
    sys.exit("usage: authority.py BASE_CLI BASE_RESULTS NEW_CLI NEW_RESULTS HELD")

base, old, candidate, new, held = map(Path, sys.argv[1:])
limits = "--max-tokens 3000000 --max-stories 10000 --max-steps 32 --max-evidence 2048".split()
case = json.loads(Path(__file__).with_name("case133").joinpath("identity.json").read_text())
prefix = held.read_bytes().split(b"\0")[33][:case["context_bytes"]].decode()


def load(folder, name):
    return json.loads((folder / name).read_bytes())["result"]


def replay(binary, folder):
    pins = (folder / "check.log").read_text().splitlines()[-1].split()
    assert len(pins) == len(set(pins)) == 3
    for prompt, steps in [(prefix, 0), ("the little", 5), ("", 1), ("a\n\nJo has a", 3)]:
        states = []
        for revision in pins:
            args = [binary, "run", f"{folder / 'model.db'}@{revision}", "--prompt", prompt,
                    "--steps", str(steps), "--seed", "42", *limits]
            prediction = json.loads(subprocess.check_output(args, timeout=90))["result"]
            assert prediction.pop("pin") == revision
            states.append(prediction)
        assert states[0] == states[2]
        if prompt == prefix:
            assert states[0]["mass"] != states[1]["mass"]
            assert states[0]["evidence"]["total"] == len(states[0]["evidence"]["items"]) == 1458
        yield states


for name in ("held.json", "confirm.json"):
    a, b = load(old, name), load(new, name)
    delta = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert delta == {"pin", "report_sha256"}, delta
    print(name, a["targets"], "targets matched")

for left, right in zip(replay(base, old), replay(candidate, new), strict=True):
    for a, b in zip(left, right, strict=True):
        assert a == b, [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
print("Matched four prompts at all three intervention revisions")
