"""Run a split of the suite on every evaluable registry model (or those matching --only), a few at a time, each
in its own bounded, niced process. Results land in results/<split>/<key>/; logs in the artifacts directory.

    .venv/bin/python scripts/run_registry.py --split smoke --jobs 4 [--only qlm-] [--extra]
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.environ.get("QLM_BENCH_ARTIFACTS") or os.path.expanduser("~/chris-source/qlm-bench-artifacts")


def command(m, a):
    base = [sys.executable, "-m", "qlm_bench.run", "--key", m["key"], "--split", a.split] + (["--extra"] if a.extra else [])
    if a.tasks:
        base += ["--tasks", a.tasks]
    if m["key"].startswith("qlm-"):
        return base + ["--model", "qlm", "--checkpoint", m["checkpoint"]]
    return base + ["--model", "hf", "--pretrained", m["pretrained"], "--revision", m["revision"], "--device", a.device]


def run(m, a):
    log = os.path.join(ART, "logs", a.split, m["key"] + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
               TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS=str(a.threads))
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(["nice", "-n", "10", "perl", "-e", f"alarm {a.timeout}; exec @ARGV"] + command(m, a),
                             cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"{m['key']}: exit {rc} in {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="smoke"), p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--only", default=""), p.add_argument("--extra", action="store_true")
    p.add_argument("--tasks"), p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2), p.add_argument("--timeout", type=int, default=6 * 3600)
    a = p.parse_args()
    reg = json.load(open(os.path.join(HERE, "registry", "models.json")))["models"]
    aliased = {m["same_as"] for m in reg if m.get("same_as")}  # run the published key, not its research twin
    ms = [m for m in reg if m["status"] == "evaluable" and m["key"].startswith(a.only) and m["key"] not in aliased]
    print(len(ms), "models", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda m: run(m, a), ms))


if __name__ == "__main__":
    main()
