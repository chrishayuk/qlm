"""Use only the public manifest's previously exposed training prefix and held panel."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
manifest = json.loads((here.parent / "lexical/natural.json").read_text())
train, held = [Path(name).read_bytes() for name in sys.argv[1:3]]
if (
    hashlib.sha256(train).hexdigest() != manifest["training_stream"]
    or hashlib.sha256(held).hexdigest() != manifest["panel"]
):
    raise ValueError("expected frozen inputs")
panel = json.loads(held)
assert len(panel) == 100 and sum(len(s.encode()) for s in panel) == 71982
assert not any("\0" in s for s in panel)
with tempfile.TemporaryDirectory() as temp:
    (Path(temp) / "train").write_bytes(b"\0".join(train.split(b"\0", 1000)[:1000]))
    (Path(temp) / "held").write_bytes("\0".join(panel).encode())
    for name in sys.argv[3:]:
        subprocess.run(
            [
                sys.executable,
                "-B",
                here / "measure.py",
                name,
                str(name) + ".natural.json",
                "1000",
            ],
            env=dict(os.environ, LEXICAL_PANEL=temp),
            check=True,
            timeout=480,
        )
