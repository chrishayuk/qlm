"""Check the composed-session boundary with existing, local checkpoint directories.

python python/tests/native_session_policy.py QLM LEGACY NATIVE
Both binaries must be built from the same source. No checkpoint is written.
"""
import json
import subprocess
import sys

import numpy as np
import qlm

PROMPTS = ("Once upon a time there was a cat. The cat",
           "Once upon a time there was a zyxwvu. The zyxwvu",
           "Once upon a time there was a zyxwvu. The xwvuts",
           "A zyxwvu had a cat. A zyxwvu had a",
           "A zyxwvu had a cat. A xwvuts had a")


def rejected(fn, error, contains):
    try:
        fn()
    except error as exc:
        assert contains in str(exc), str(exc)
    else:
        raise AssertionError("accepted unsupported policy")


def main(binary, legacy, native):
    def forbidden(*args):
        raise AssertionError("called a Python policy")

    old = qlm.load(legacy)
    assert old.sections.read_policy() and old.sections.read_templates() is None
    for begin in (lambda: old.session(64), lambda: old.composition.session(old.engine, 64)):
        rejected(begin, ValueError, "derivation policy")
    print("legacy refused", old.id)

    model = qlm.load(native)
    assert model.sections.read_templates() is not None
    assert model.sections._same_stages(old.composition)
    assert old.sections._same_stages(model.composition)
    rejected(lambda: model.sections._same_stages(None), TypeError, "Composition")
    requests = "".join(json.dumps(dict(prompt=t, max_tokens=1, distribution=True)) + "\n"
                       for t in PROMPTS)
    args = [binary, "run", native]
    output = subprocess.check_output(args, input=requests.encode(), timeout=120)
    assert output == subprocess.check_output(args, input=requests.encode(), timeout=120)
    header, *rows = map(json.loads, output.splitlines())
    assert header["checkpoint_id"] == model.id
    assert header["engine_revision"] == qlm.ENGINE_REVISION
    assert len(rows) == len(PROMPTS)
    for text, row in zip(PROMPTS, rows):
        s = model.session(4096)
        s.push_text(text)
        record = s._s.record()
        assert record["read_policy"] == row["record"]["read_policy"] == "composition"
        rejected(lambda: model.session(64, read_policy=forbidden), TypeError, "read_policy")
        rejected(lambda: model.composition.session(model.engine, 64, read_policy=forbidden),
                 TypeError, "read_policy")
        assert record == s._s.record()
        assert list(map(int, s.ids)) == row["prompt_ids"]
        # JSON has no negative infinity. Require an exact match of masks
        # before comparing finite IEEE-754 values, including signed zeros.
        logp = row["distribution"]["log_probs"]
        current = s.next_log_probs()
        assert np.isneginf(current).tolist() == [p is None for p in logp]
        assert np.all(np.isfinite(current) | np.isneginf(current))
        row_bits = np.asarray([p for p in logp if p is not None], dtype="<f8").tobytes()
        assert current[np.isfinite(current)].astype("<f8").tobytes() == row_bits
        s.generate(1)
        assert s.ids[-1:] == row["ids"]
        assert s._s.story_diagnostics()["replay"] is None
    print("native", model.id, "exact rows, choices and replay", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
