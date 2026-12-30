"""Public-CLI minimum control. The toy corpus and every metric are test-only."""
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from check_replay import canonical, compare, rows, run


def documents(n):
    rng = random.Random(703)
    docs = []
    for a, b in (("oak", "elm"), ("elm", "oak")):
        for _ in range(10):
            pad = rng.choice(["", " in", " it in"])
            docs.extend(f"cue {a} {b}{pad} cue {a if j < n else b}" for j in range(4))
    rng.shuffle(docs)
    return "\n".join(docs) + "\n"


def wire(requests):
    return "".join(canonical(r) + "\n" for r in requests).encode()


def probability(d, word):
    return math.exp(d["log_probs"][d["vocab"].index(word)])


def require(condition, why):
    if not condition:
        raise ValueError(why)


def without_log(row):
    evidence = dict(row["evidence"])
    origin = dict(evidence["provenance"])
    origin.pop("interventions", None)
    return canonical(dict(row, evidence=dict(evidence, provenance=origin)))


def control(cli, n):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs").write_text(documents(n))
        args = ("acquire docs model ledger 2026-12-27T19:30:00Z "
                "128 32 4096 50000 8 1200 16 65536").split()
        fit = json.loads(subprocess.check_output([cli, *args], cwd=root, timeout=300))
        require(fit["stop"] == "local_exhaustion", "incomplete acquisition")
        requests = [dict(prompt=" ".join([cue, a, b] + ["drift"] * gap + [cue]),
                         distribution=True, max_tokens=1)
                    for cue in ("cue", "zen") for gap in (0, 1, 4, 8, 16)
                    for a, b in (("amber", "coral"), ("coral", "amber"))]
        model = root / "model"
        before = subprocess.check_output([cli, "run", "model"], cwd=root,
                                         input=wire(requests), timeout=60)
        cold = run(cli, model, wire(requests), 60)
        require(cold == before, "post-save cold replay drift")
        header, *answers = rows(before)
        compare(requests, answers, rows(cold), header["engine_revision"], fit["checkpoint_id"])
        scores = {"cue": [], "zen": []}
        for r, answer in zip(requests, answers):
            cue, a, b, *_ = r["prompt"].split()
            d = answer["distribution"]
            p, q = probability(d, a), probability(d, b)
            require(p + q > 0, "absent candidate pair")
            scores[cue].append((p / (p + q), p + q))
        metrics = {}
        for cue, samples in scores.items():
            metrics[cue] = dict(matched=sum(abs(s - n / 4) < 1e-12 for s, _ in samples),
                                mean_abs_error=sum(abs(s - n / 4) for s, _ in samples) / len(samples),
                                pair_mass=sum(m for _, m in samples) / len(samples))
        # Keep the transfer miss visible without making future improvement fail CI.
        print(canonical(dict(target=n / 4, checkpoint=fit["checkpoint_id"], **metrics)), flush=True)
        require(metrics["cue"]["matched"] == 10, "minimum familiar-cue calibration lost")
        if n != 2:
            require(all((s - 0.5) * (n - 2) > 0 for s, _ in scores["zen"]),
                    "renamed cue lost the previously correct preference")

        d = answers[2]["distribution"]
        handles = [t[0] for t in d["evidence"]["tokens"]]
        source = handles[0]
        edits = []
        for distance in (1, 2):
            dest = handles[distance]
            cut = dict(distance=distance, changes=[dict(source=source, old=dest, new=None)])
            undo = dict(distance=distance, changes=[dict(source=source, old=None, new=dest)])
            edits.append(dict(requests[2], max_tokens=0, edits=[cut, undo]))
        edits.append(dict(requests[2], max_tokens=0, edits=[{"from": source, "to": handles[2]}]))
        edited = run(cli, model, wire(edits), 60)
        repeat = run(cli, model, wire(edits), 60)
        require(edited == repeat, "intervention replay drift")
        edited_rows = rows(edited)
        compare(edits, edited_rows[1:], rows(repeat), header["engine_revision"], fit["checkpoint_id"])
        for word, result in zip(("amber", "coral", None), edited_rows[1:]):
            require(canonical(result["distribution"]) == canonical(d), "intact witness drift")
            steps = result["interventions"]
            if word:
                require(probability(steps[0], word) < 1e-8 < probability(d, word),
                        f"removal failed for {word}")
            require(len(steps[-1]["evidence"]["provenance"]["interventions"]) == len(steps),
                    "missing edit history")
            require(without_log(steps[-1]) == without_log(d), "restoration or sham drift")


if __name__ == "__main__":
    for count in (1, 2, 3):
        control(Path(sys.argv[1]).resolve(), count)
