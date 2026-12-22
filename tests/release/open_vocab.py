"""Run public copy and spelling compatibility probes on a DEL4 migration fixture."""

from pathlib import Path
import json
import subprocess
import sys

from frozen import checkpoint, digest, require, sha

MODEL = "df079e6c60596b4e6053b180285cca97feef9ff7f00869bed05fe85f84079618"
PROMPTS = (
    "Once upon a time there was a cat. The cat",
    "Once upon a time there was a zyxwvu. The zyxwvu",
    "Once upon a time there was a zyxwvu. The xwvuts",
    "A zyxwvu had a cat. A zyxwvu had a",
    "A zyxwvu had a cat. A xwvuts had a",
)
requests = b"".join(
    json.dumps(dict(prompt=p, max_tokens=1, distribution=True)).encode() + b"\n"
    for p in PROMPTS
)


def run(binary, model, revision):
    output = subprocess.check_output(
        [binary, "run", model], input=requests, timeout=120
    )
    rows = output.splitlines()
    require(len(rows) == len(PROMPTS) + 1, len(rows))
    header = json.loads(rows[0])
    require(
        header["checkpoint_id"] == MODEL and header["engine_revision"] == revision,
        header.keys(),
    )
    for i, line in enumerate(rows[1:]):
        row = json.loads(line)
        require(row["record"]["engine_revision"] == revision, i)
        require((max(row["prompt_ids"]) >= 8526) == (i > 0), i)
        dist = row["distribution"]
        require(dist["log_probs"] and len(row["ids"]) == 1, i)
        require(
            any(
                d["family"] == "copy" and d["terms"]["places"]
                for d in dist["evidence"]["decisions"]
            ),
            i,
        )
    return output


model, *pairs = sys.argv[1:]
model = Path(model)
checkpoint(model, MODEL)
require(
    len(pairs) >= 4 and len(pairs) % 2 == 0,
    "need baseline and candidate CLI/revision pairs",
)
original = None
for binary, revision in zip(pairs[::2], pairs[1::2]):
    print(revision, sha(Path(binary)), flush=True)
    raw = run(binary, model, revision)
    require(raw == run(binary, model, revision), "cold process mismatch")
    canonical = raw.replace(
        b'"engine_revision":"' + revision.encode() + b'"', b'"engine_revision":""'
    )
    require(
        digest(canonical)
        == "3a2791c64cc339b7235053c27d10f2477c65e0622bd9582f6a8cbe15c47bb5bd",
        "drift from archived spelling and copy responses",
    )
    if original is None:
        original = canonical
    require(original == canonical, "response drift")
    print(len(PROMPTS), "exact", digest(canonical), flush=True)
