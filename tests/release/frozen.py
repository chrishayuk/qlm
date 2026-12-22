"""Verify archived development inputs and exact Rust inference. No training."""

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


def checkpoint(path, expected):
    m = read(path / "manifest.json")
    require(m["checkpoint_id"] == expected, path)
    for record in [m["vocab"], *m["arrays"].values()]:
        f = path / record["file"]
        require(sha(f) == record["sha256"], f)
    print(expected, len(m["arrays"]), "arrays and vocabulary verified", flush=True)


def panel(binary, revision, model, payload, count, expected, reference):
    with tempfile.TemporaryFile() as stream:
        stream.write(payload)
        stream.seek(0)
        with subprocess.Popen(
            [binary, "run", model], stdin=stream, stdout=subprocess.PIPE
        ) as p:
            header = next(p.stdout)
            meta = json.loads(header)
            require(
                meta["engine_revision"] == revision
                and meta["checkpoint_id"] == expected,
                meta,
            )
            raw, normal = hashlib.sha256(header), hashlib.sha256()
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
                normal.update(
                    hashlib.sha256(line.replace(field, expected_field)).digest()
                )
            require(p.wait() == 0, "CLI failure")
    return raw.hexdigest(), normal.hexdigest()


def main(q, binary, revision):
    base = q / "native2-20261222"
    matrix = base / "delivery/matrix"
    pre = base / "pretrain"
    native = q / "run-20261221/final/del4-native-1"
    composed = q / "run-20261222/compose-005-repro-a1302561/regulated"
    n_id = "d551bac50c11cc6148c335a0dbe4ad9f513e04fd1d3abc6f7113d68b30231a45"
    c_id = "6148019aa330b35f61826ef8f7bcc4230c8e7f1aab952c7625d98102b3a94394"
    checkpoint(native, n_id)
    checkpoint(composed, c_id)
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
    for model, body, count, cid, old, target in [
        (
            native,
            (matrix / "openings").read_bytes(),
            200,
            n_id,
            "3964c6f4cb2448a72ac44717a4967dfad23bb633",
            "cdc2fdfa1567e342f62031876277abb7aa836fe6fa619769fc6d98288bf756fa",
        ),
        (
            composed,
            payload,
            800,
            c_id,
            "138059bffeebeef9d2468fc4d73a021a2c33d526",
            "8738647396e1d92868bad9e1b2a20d85da4ec2ad564ea3fee5e2991c4a644c71",
        ),
    ]:
        first = panel(binary, revision, model, body, count, cid, old)
        print(cid, count, *first, flush=True)
        require(first[1] == target, "response drift after revision normalization")
        require(
            first == panel(binary, revision, model, body, count, cid, old),
            "cold replay differs",
        )
        print("exact cold replay", count, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3])
