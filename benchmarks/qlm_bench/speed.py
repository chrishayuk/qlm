"""Inference speed, measured the same way for every model: prompt processing (scoring 20 fixed TinyStories
validation stories) and greedy generation (10 prompts × 200 tokens), single-threaded engine calls, repeated, median
reported with the load average at the time. Machine load changes the absolute numbers, so compare models measured
back to back in one call.

    .venv/bin/python -m qlm_bench.speed KEY=CHECKPOINT [KEY=CHECKPOINT ...] [--loader FILE.py:FN for backend:SPEC]
    e.g.  qlm-fr=fr  base=research:<dir>  cand=backend:/path/spec.json
"""
import argparse
import json
import os
import statistics
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = ("hf://datasets/roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/"
      "validation-00000-of-00001-869c898b519ad725.parquet")


def backend_for(ref, loader):
    if ref.startswith("backend:"):
        import importlib.util

        path, fn = loader.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("qlm_bench_speed_loader", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, fn)(ref[len("backend:"):])
    from .backend import QLMBackend
    from .registry import resolve

    return QLMBackend(resolve(ref))


def once(b, stories):
    t0, n = time.perf_counter(), 0
    for text in stories:
        ids = b.encode(text)
        s = b.session(len(ids) + 1)
        for t in ids:
            s.push(t)
        n += len(ids)
    score = n / (time.perf_counter() - t0)
    t0, g = time.perf_counter(), 0
    for text in stories[:10]:
        ids = b.encode(" ".join(text.split()[:20]))
        s = b.session(len(ids) + 201)
        for t in ids:
            s.push_unscored(t)
        for _ in range(200):
            lp = s.next_log_probs()
            s.push_unscored(int(lp.argmax()))
            g += 1
    return score, g / (time.perf_counter() - t0)


def main():
    from datasets import load_dataset

    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+"), p.add_argument("--loader"), p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    stories = load_dataset("parquet", data_files={"v": TS}, split="v")["text"][:20]
    out = {"load_average_start": os.getloadavg(), "models": {}}
    bs = {kv.split("=", 1)[0]: backend_for(kv.split("=", 1)[1], a.loader) for kv in a.models}
    for r in range(a.repeats):  # interleaved, so load drifts affect every model alike
        for k, b in bs.items():
            sc, gen = once(b, stories)
            out["models"].setdefault(k, {"score": [], "generate": []})
            out["models"][k]["score"].append(sc)
            out["models"][k]["generate"].append(gen)
    for k, v in out["models"].items():
        v["score_tokens_per_s"] = statistics.median(v["score"])
        v["generate_tokens_per_s"] = statistics.median(v["generate"])
        print(f"{k}: score {v['score_tokens_per_s']:.0f} tok/s, generate {v['generate_tokens_per_s']:.0f} tok/s")
    out["load_average_end"] = os.getloadavg()
    d = os.path.join(HERE, "results", "diagnostics", "speed")
    os.makedirs(d, exist_ok=True)
    name = time.strftime("%Y%m%dT%H%M%S") + ".json"
    json.dump(out, open(os.path.join(d, name), "w"), indent=1)
    print("load", out["load_average_start"], "->", out["load_average_end"], "; wrote", name)


if __name__ == "__main__":
    main()
