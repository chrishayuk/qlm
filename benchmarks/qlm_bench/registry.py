"""The model registry: every model the benchmarks measure or mean to, with its lineage and why it can or cannot be
evaluated. Rebuilt from the checkpoints' own manifests (nothing typed by hand except the reference models and the
rows that have no checkpoint), so lineage stays what the training code recorded.

    .venv/bin/python -m qlm_bench.registry            # writes registry/models.json

QLM keys: ``qlm-<published name>`` for published checkpoints, ``qlm-r-<directory>`` for research checkpoints in
$QLM_RESEARCH_CKPT (default ~/chris-source/esoteric/q-lm/ckpt).
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
RESEARCH = os.environ.get("QLM_RESEARCH_CKPT") or os.path.expanduser("~/chris-source/esoteric/q-lm/ckpt")

REFERENCES = [
    {"key": "gpt2", "pretrained": "openai-community/gpt2", "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e", "parameters": "124M", "role": "historical reference; adapter validation"},
    {"key": "smollm2-135m", "pretrained": "HuggingFaceTB/SmolLM2-135M", "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "parameters": "135M", "role": "small-model competitor"},
    {"key": "qwen3-0.6b-base", "pretrained": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "parameters": "0.6B", "role": "first competitive milestone (base)"},
    {"key": "qwen3-0.6b", "pretrained": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "parameters": "0.6B",
     "role": "first competitive milestone (post-trained; thinking disabled, no chat template, same prompts as base)"},
]

NOT_EVALUABLE = [
    {"key": "qlm-untrained", "track": "pre-training", "status": "not-available",
     "reason": "no untrained checkpoint exists in the engine's format; every checkpoint has a fitted readout"},
    {"key": "qlm-mid-capabilities", "track": "mid-training", "status": "unsupported",
     "reason": "the MidCorpus capabilities (150 capabilities and 47 composites, acquired by qlm-synth search) take "
               "structured inputs such as arithmetic.factorial [5]; public text benchmarks cannot be posed to them directly"},
    {"key": "qlm-mid-merged", "track": "mid-training", "status": "unsupported",
     "reason": "merged capability libraries: as qlm-mid-capabilities"},
    {"key": "qlm-mid-ground-g4frozen", "track": "both", "status": "integration-pending",
     "parent": "qlm-r-ctx100k-ro30000-H1@3+K4@3-coopFR-story-open-g3H2xL",
     "reason": "MID-GROUND-001's frozen word-problem learner (q-lm mid/ground004.py, h2xl+words, direct, lam 0.1; "
               "docs/mid/ground-001-g4-freeze.md): reads a problem's text, chooses op(i,j) or op2(op1(i,j),k) over "
               "add/absdiff/mul/rem/max2 and computes it. Its G4 primary used NATIVE (supplied) arithmetic (ground003.calc); "
               "execution on acquired programs was a separate coverage report (ground004_acquired.py). Research code, not "
               "an engine checkpoint; reads the problem text, not the harness's few-shot prompt. Integration approved "
               "(2026-12-07) as separate arms: frozen as is, + lossless number adapter, + expanded operations, oracle "
               "grounding; native and acquired execution reported apart. Deferred: the overnight run is pre-training only"},
    {"key": "qlm-combined", "track": "both", "status": "not-available",
     "reason": "no model yet joins a pre-trained language checkpoint with mid-trained capabilities"},
]


def research_rows():
    rows = []
    if not os.path.isdir(RESEARCH):
        return rows
    for d in sorted(os.listdir(RESEARCH)):
        p = os.path.join(RESEARCH, d, "manifest.json")
        if not os.path.isfile(p):
            continue
        m = json.load(open(p))
        pv, cfg = m.get("provenance", {}), m.get("config", {})
        rows.append({
            "key": "qlm-r-" + d, "track": "pre-training", "status": "evaluable", "checkpoint": "research:" + d,
            "checkpoint_id": m["checkpoint_id"], "derived_from_id": pv.get("derived_from"), "created": m.get("created"),
            "arm": cfg.get("arm"), "train_sentences": m.get("data", {}).get("train_sentences"),
            "story_memory": "story" in cfg, "producer": pv.get("producer"), "note": pv.get("note"),
            "research_revision": pv.get("research_revision"), "published": False,
        })
    return rows


def resolve(checkpoint):
    """A registry checkpoint reference as qlm.load takes it: ``research:DIR`` is DIR under $QLM_RESEARCH_CKPT."""
    return os.path.join(RESEARCH, checkpoint[len("research:"):]) if checkpoint.startswith("research:") else checkpoint


def build():
    pub = json.load(open(os.path.join(REPO, "checkpoints.json")))["checkpoints"]
    rows = research_rows()
    by_id = {r["checkpoint_id"]: r for r in rows}
    for name, c in pub.items():
        r = by_id.get(c["checkpoint_id"])
        row = {"key": "qlm-" + name, "track": "pre-training", "status": "evaluable", "checkpoint": name,
               "checkpoint_id": c["checkpoint_id"], "published": True, "description": c["description"],
               "same_as": r["key"] if r else None}
        if r:
            for k in ("derived_from_id", "created", "arm", "train_sentences", "story_memory"):
                row[k] = r[k]
        rows.insert(0, row)
    ids = {r["checkpoint_id"]: r["key"] for r in rows if r["key"].startswith("qlm-r-")}
    for r in rows:
        if r.get("derived_from_id"):
            r["parent"] = ids.get(r["derived_from_id"], "unregistered:" + r["derived_from_id"][:12])
        r["mid_training"] = None  # no checkpoint carries mid-trained capabilities yet
    refs = [dict(x, track="reference", status="evaluable") for x in REFERENCES]
    return {"note": __doc__.strip().splitlines()[0], "models": rows + NOT_EVALUABLE + refs}


def main():
    reg = build()
    os.makedirs(os.path.join(HERE, "registry"), exist_ok=True)
    with open(os.path.join(HERE, "registry", "models.json"), "w") as f:
        json.dump(reg, f, indent=1, sort_keys=True)
    print(len(reg["models"]), "models")


if __name__ == "__main__":
    main()
