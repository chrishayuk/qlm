"""Local acquisition and held-panel accounting through the public CLI only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def execute(args):
    # Isolate each child's peak. RUSAGE_CHILDREN in a long-lived driver reports
    # a cumulative maximum rather than the peak of the most recent operation.
    import resource
    start = time.monotonic_ns()
    with Path(args[0]).open("xb") as out:
        result = subprocess.run(args[1:], stdout=out, timeout=360)
    elapsed = time.monotonic_ns() - start
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps(dict(wall_ns=elapsed, cpu_s=used.ru_utime+used.ru_stime,
                          peak_rss_bytes=used.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                          returncode=result.returncode)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("held", type=Path)
    p.add_argument("blocks", type=Path, nargs="+", help="Initial training followed by new blocks only")
    p.add_argument("--format", choices=("lines", "nul"), required=True)
    args = p.parse_args()
    if sys.platform not in ("darwin", "linux") or not 2 <= len(args.blocks) <= 32:
        p.error("use macOS or Linux and 2 to 32 ordered blocks")
    root = args.output
    root.mkdir(mode=0o700)
    db = root/"model.db"
    limits = dict(max_stories=10000, max_tokens=3000000, max_steps=32, max_evidence=32)
    flags = [x for k,v in limits.items() for x in ("--"+k.replace("_","-"), str(v))]
    loc = str(db)

    def call(name, command, *extra, capture=False):
        target = root/(name+".json")
        opts = [*extra, *flags]
        if capture:
            opts += ["--capture", json.dumps(dict(level="SUMMARY", experiment="learning-cost",
                      request=name, max_events=8, max_bytes=8192, every=1))]
        cost = json.loads(subprocess.check_output([sys.executable, "-B", __file__, "--child",
                         target, args.worker, command, loc, *opts], timeout=380))
        (root/(name+".cost.json")).write_text(json.dumps(cost))
        if cost["returncode"]:
            raise RuntimeError(f"{name} failed, inspect the new directory and model head")
        out = json.loads(target.read_bytes())
        if capture:
            cost["runtime_ns"] = out["telemetry"]["elapsed_ns"]
            cost["work"] = out["telemetry"]["work"]
        return out["result"], cost

    def method(name, op, params):
        path = root/(name+".input.json")
        path.write_text(json.dumps(params, allow_nan=False))
        return call(name, "call", "--method", op, "--params", path)[0]

    previous = None
    points, records, docs = [], [], []
    held = args.held.read_bytes()
    for i, block in enumerate(args.blocks):
        raw = block.read_bytes()
        text = raw.decode()
        if args.format == "lines":
            if "\r" in text or "\0" in text:
                raise ValueError("use LF-only story files for reproducible byte identities")
            docs.extend(text.removesuffix("\n").split("\n"))
        else:
            docs.extend(text.split("\0"))
        meta, fit = call(f"{i}-fit", "append" if i else "fit", "--input", block,
                         "--format", args.format, capture=True)
        if (meta.get("parent") != previous or meta["stories"] != len(docs)
                or block.read_bytes() != raw):
            raise ValueError("training inputs or revision chain changed")
        loc = str(db)+"@"+meta["pin"]
        learning = method(f"{i}-learning","model.learning",{})
        size = method(f"{i}-storage","model.resources",{})
        report, evaluation = call(f"{i}-evaluate", "evaluate", "--input", args.held,
                                  "--format", args.format, capture=True)
        if args.held.read_bytes() != held or size["head"] != meta["pin"]:
            raise ValueError("held input or repository changed")
        delta = size["total_bytes"]-(records[-1]["storage"]["total_bytes"] if i else 0)
        points.append(dict(report=report, learning=learning))
        records.append(dict(parent=previous, pin=meta["pin"], added_file_sha256=digest(raw),
                            added_stories=meta["stories"]-(points[-2]["learning"]["stories"] if i else 0),
                            ordered_nul_sha256=digest("\0".join(docs).encode()), fit=fit,
                            evaluation=evaluation, storage=size, repository_delta_bytes=delta))
        previous = meta["pin"]
    curve = method("curve","benchmark.curve",dict(points=points))
    for pair, rec in zip(curve["pairs"],records[1:],strict=True):
        net = pair["gross_bits_saved"]-pair["gross_bits_lost"]
        elapsed = rec["fit"]["wall_ns"]
        rec["net_held_bits_per_fit_wall_second"] = net * 1e9 / elapsed if elapsed else None
    result = dict(schema="qlm.learning_cost.v1", worker_sha256=digest(args.worker.read_bytes()),
                  limits=limits, seed=None, platform=sys.platform, held_file_sha256=digest(held),
                  runs=records, curve=curve)
    (root/"study.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(root/"study.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        execute(sys.argv[2:])
    else:
        main()
