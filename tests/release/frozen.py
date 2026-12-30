"""Replay the 1,000 recorded answers of the two frozen models from their saved revisions, each time in a new process.
No training.

The answers were recorded when the models were checkpoints. A revision has another name than the checkpoint it was
published from, so an answer may differ in the engine's revision and in the model's name, and in nothing else: with
those two put back, every line has to give the digest that was recorded then.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def panel(binary, revision, model, payload, count, pin, recorded_as, reference):
    with tempfile.TemporaryFile() as stream:
        stream.write(payload)
        stream.seek(0)
        with subprocess.Popen(
            [binary, "run", f"{model}@{pin}"], stdin=stream, stdout=subprocess.PIPE
        ) as p:
            header = next(p.stdout)
            meta = json.loads(header)
            require(
                meta["engine_revision"] == revision
                and meta["checkpoint_id"] == pin,
                meta,
            )
            raw, normal, named = hashlib.sha256(header), hashlib.sha256(), 0
            for i, line in zip(range(count), p.stdout, strict=True):
                obj = json.loads(line)
                require(
                    "error" not in obj
                    and obj["ids"]
                    and obj["record"]["engine_revision"] == revision,
                    i,
                )
                if count == 800 and i < 600:
                    require(
                        obj["distribution"]["log_probs"]
                        and obj["distribution"]["evidence"],
                        i,
                    )
                field = b'"engine_revision":"' + revision.encode() + b'"'
                expected_field = b'"engine_revision":"' + reference.encode() + b'"'
                require(field in line, i)
                raw.update(line)
                line = line.replace(field, expected_field)
                named += line.count(pin.encode())
                line = line.replace(pin.encode(), recorded_as.encode())
                normal.update(hashlib.sha256(line).digest())
            require(p.wait() == 0, "CLI failure")
    return raw.hexdigest(), normal.hexdigest(), named


def main(q, binary, revision):
    base = q / "native2-20261222"
    matrix = base / "delivery/matrix"
    pre = base / "pretrain"
    native = q / "revisions-20261230/native/model.qlm"
    composed = q / "revisions-20261230/composed/model.qlm"
    n_pin = "71959c43d768260a799585eb2d3355e0e72c2d352760ab2ec542f015b0a41bcc"
    c_pin = "2ff0742664d12906d761e4fd5cca8f630dfd38ffa9b9c85bd42ef7ce46d612a4"
    n_id = "d551bac50c11cc6148c335a0dbe4ad9f513e04fd1d3abc6f7113d68b30231a45"
    c_id = "6148019aa330b35f61826ef8f7bcc4230c8e7f1aab952c7625d98102b3a94394"
    items = read(pre / "items.json")[:600]
    prompts = [dict(prompt=x[2], max_tokens=1, distribution=True) for x in items]
    stories = [
        json.loads(x) for x in (pre / "stories.jsonl").read_bytes().splitlines()[:200]
    ]
    payload = b"".join(json.dumps(x).encode() + b"\n" for x in prompts + stories)
    require(
        digest(payload)
        == "5461b7f127fc87b6cd8f3c52c44e47c745eedd716037f2c80564eb4e9597afcf",
        "panel drift",
    )
    print("binary", sha(binary), "revision", revision, flush=True)
    for model, pin, body, count, cid, old, target, names in [
        (
            native,
            n_pin,
            (matrix / "openings").read_bytes(),
            200,
            n_id,
            "3964c6f4cb2448a72ac44717a4967dfad23bb633",
            "0329af430262bc6ebe31f765e49182c28e7552d62366c8531a98aa2975c634e4",
            400,
        ),
        (
            composed,
            c_pin,
            payload,
            800,
            c_id,
            "138059bffeebeef9d2468fc4d73a021a2c33d526",
            "36a9fcf3f8df2c158bfac4490e7216bd81ef3cc8544feeda18a815ae5b6aa2c3",
            2800,
        ),
    ]:
        first = panel(binary, revision, model, body, count, pin, cid, old)
        print(pin, count, *first, flush=True)
        require(first[2] == names, "the model's name stands elsewhere than recorded")
        require(first[1] == target, "an answer differs in more than the two names")
        require(
            first == panel(binary, revision, model, body, count, pin, cid, old),
            "cold replay differs",
        )
        print("exact cold replay", count, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3])
