"""Public-CLI minimum control. The toy corpus and every metric are test-only."""
import argparse
import json
from pathlib import Path
import random
import subprocess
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


def requests_for_panel():
    return [dict(prompt=" ".join([cue, a, b] + ["drift"] * gap + [cue]),
                 distribution=True, max_tokens=1)
            for cue in ("cue", "zen") for gap in (0, 1, 4, 8, 16)
            for a, b in (("amber", "coral"), ("coral", "amber"))]


def export_fixtures(root):
    # These are observations only. Do not export policies, links or model weights.
    root.mkdir()
    for n in range(5):
        (root / f"observations-{n}.txt").write_text(documents(n), encoding="utf-8")
    (root / "requests.jsonl").write_bytes(wire(requests_for_panel()))


def log_probability(d, word):
    return d["log_probs"][d["vocab"].index(word)]


def measure(evaluator, n, pairs):
    data = "".join(f"{a} {b}\n" for a, b in pairs)
    result = subprocess.check_output([evaluator, str(n)], input=data, text=True, timeout=10)
    matched, error, mass = result.split()
    return dict(matched=int(matched), mean_abs_error=float(error), pair_mass=float(mass))


def require(condition, why):
    if not condition:
        raise ValueError(why)


def without_log(row):
    evidence = dict(row["evidence"])
    origin = dict(evidence["provenance"])
    origin.pop("interventions", None)
    return canonical(dict(row, evidence=dict(evidence, provenance=origin)))


def control(cli, n, evaluator):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs").write_text(documents(n))
        args = ("acquire docs model ledger 2026-12-27T19:30:00Z "
                "128 32 4096 50000 8 1200 16 65536").split()
        fit = json.loads(subprocess.check_output([cli, *args], cwd=root, timeout=300))
        require(fit["stop"] == "local_exhaustion", "incomplete acquisition")
        requests = requests_for_panel()
        model = root / "model"
        before = subprocess.check_output([cli, "run", "model"], cwd=root,
                                         input=wire(requests), timeout=60)
        cold = run(cli, model, fit["checkpoint_id"], wire(requests), 60)
        require(cold == before, "post-save cold replay drift")
        header, *answers = rows(before)
        compare(requests, answers, rows(cold), header["engine_revision"], fit["checkpoint_id"])
        scores = {"cue": [], "zen": []}
        for r, answer in zip(requests, answers):
            cue, a, b, *_ = r["prompt"].split()
            d = answer["distribution"]
            scores[cue].append((log_probability(d, a), log_probability(d, b)))
        metrics = {cue: measure(evaluator, n, pairs) for cue, pairs in scores.items()}
        # Keep the transfer miss visible without making future improvement fail CI.
        print(canonical(dict(target=n / 4, checkpoint=fit["checkpoint_id"], **metrics)), flush=True)
        require(metrics["cue"]["matched"] == 10, "minimum familiar-cue calibration lost")
        if n != 2:
            require(all((a - b) * (n - 2) > 0 for a, b in scores["zen"]),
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
        edited = run(cli, model, fit["checkpoint_id"], wire(edits), 60)
        repeat = run(cli, model, fit["checkpoint_id"], wire(edits), 60)
        require(edited == repeat, "intervention replay drift")
        edited_rows = rows(edited)
        compare(edits, edited_rows[1:], rows(repeat), header["engine_revision"], fit["checkpoint_id"])
        for word, result in zip(("amber", "coral", None), edited_rows[1:]):
            require(canonical(result["distribution"]) == canonical(d), "intact witness drift")
            steps = result["interventions"]
            if word:
                # The suppressed probability must fall below 1e-8 in natural log units.
                cutoff = -18.420680743952367
                require(log_probability(steps[0], word) < cutoff < log_probability(d, word),
                        f"removal failed for {word}")
            require(len(steps[-1]["evidence"]["provenance"]["interventions"]) == len(steps),
                    "missing edit history")
            require(without_log(steps[-1]) == without_log(d), "restoration or sham drift")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("cli", nargs="?", type=Path)
    source.add_argument("--fixtures", type=Path, help="write observations and requests to a new directory")
    args = parser.parse_args()
    if args.fixtures:
        export_fixtures(args.fixtures)
    else:
        with tempfile.TemporaryDirectory() as tools:
            metrics = Path(tools) / "metrics"
            src = Path(__file__).with_name("occurrence_metrics.rs")
            subprocess.run(["rustc", "--edition=2021", "-Dwarnings", src, "-o", metrics],
                           check=True, timeout=60)
            for count in (1, 2, 3):
                control(args.cli.resolve(), count, metrics)
