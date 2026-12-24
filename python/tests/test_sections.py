"""Checkpoint sections from Python (qlm.write_sections, qlm.CheckpointSections, Model.encode/decode), on the
checkpoint bench/compose/section_fixtures.rs writes for the frozen candidate ov-st-mix4em:

1. backward compatibility: the published checkpoints (cached bc and fr) and the candidate's base checkpoint load as
   before (same ids, no sections); their encode/decode is the closed-vocabulary text layer, equal to the research
   CandidateBackend's (unknown words <unk>);
2. open-vocabulary text: Model.encode/decode against the research text layer (v6/openvocab.py over
   v6/engine_candidate.py) on the frozen 62 documents of test_spell.py. Compare supported ids and all decoded text.
   Require the 60 literal <unk> cases to refuse and compare their supported controls;
3. distributions: the base model of the checkpoint (its model sections: refitted readout, story read, interaction
   block) against the research CandidateBackend(dv3-ro100k-engine) at every position of documents; then the candidate
   composed from the checkpoint alone (that base -> exact memory -> mask term -> slots -> spell; all transitions
   on the engine document) against the research backend;
4. load time and memory of the sections.

    QLM_ARCH=../esoteric/q-lm-arch QEXP_LOG=- python python/tests/test_sections.py CKPT [--docs 6]
"""
import argparse, json, os, resource, sys, time

import numpy as np
import qlm

A = os.path.abspath(os.environ.get("QLM_ARCH") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "esoteric", "q-lm-arch"))
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--spec", default="docs/tables/explore/candidates/ov-st-mix4em.json")
ap.add_argument("--docs", type=int, default=6, help="documents scored end to end (3)")
ap.add_argument("--out", default=None)
args = ap.parse_args()
CK = os.path.abspath(args.ckpt)
sys.path.insert(0, os.path.join(A, "v6"))
os.chdir(A)
import openvocab as O  # noqa: E402

fails, report = [], {}


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


def refused(f):
    try:
        f()
    except ValueError:
        return True
    return False


# 1. backward compatibility
cache = os.environ.get("QLM_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "qlm")
for name in ("bc", "fr"):
    if not os.path.isdir(os.path.join(cache, name)):
        print(f"  skip {name}: not cached at {cache}")
        continue
    m = qlm.load(name, offline=True)
    want = json.load(open(os.path.join(cache, name, "manifest.json")))["checkpoint_id"]
    p = m.predict("the dog ran to the", top=3)
    t = "The dog ran to the Zorblat. It was happy!"
    want_ids = [m.index[w] for w in ("the", "dog", "ran", "to", "the")] + [m.index["<unk>"], m.index["."], m.END] + \
        [m.index[w] for w in ("it", "was", "happy", "!")]
    check(m.id == want and m.sections is None and qlm.CheckpointSections(m.path).is_empty and m.encode(t) == want_ids
          and m.decode(want_ids) == "the dog ran to the <unk>.\nit was happy!" and refused(lambda: m.decode([m.END + 1])),
          f"published {name}: id {m.id[:12]}… unchanged, no sections, closed-vocabulary encode/decode; predicts {p}")
    report[f"published_{name}"] = {"id": m.id, "top3": [(w, round(x, 6)) for w, x in p]}

ov = O.OVBackend(args.spec)
st = ov.inner; ent = st.inner; mix = ent.inner; cand = mix.inner
base_path = os.path.join(A, cand.spec["base"])
bm = qlm.load(base_path)
check(bm.id == cand.spec["base_checkpoint_id"] and bm.sections is None, f"candidate base {bm.id[:12]}… (format v1) loads as before")
docs_ce = [cand.encode(t) == bm.encode(t) and cand.decode(cand.encode(t)) == bm.decode(bm.encode(t))
           for t in ["Zorblat met Ezra at 7. Zorblat smiled.", "lily had a red ball. she liked it!\" said tom."]]
check(all(docs_ce), "closed-vocabulary encode/decode of the base equal the research CandidateBackend's")

t0 = time.time(); rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
model = qlm.load(CK)
t_load = time.time() - t0
sec = model.sections
check(sec is not None and sec.composition == ["exact_memory", "mask_terms", "slots", "spell"], f"candidate checkpoint: {model!r}")
check(model.engine.v == bm.engine.v and model.vocab == bm.vocab and
      sec.model_sections == ["readout_refit", "story_read", "interaction"], f"model sections {sec.model_sections}")
report["load_seconds"] = t_load
report["maxrss_growth_mb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1e6  # bytes on macOS

# 2. text: the 62 documents of test_spell.py
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st_ = {}
for i, (s_, line) in enumerate(zip(sid, lines)):
    st_.setdefault(s_, []).append((i, line))
held = [" ".join(line for _, line in v) + " ." for v in st_.values() if v[0][0] >= 3000]
with_oov = [t for t in held if ov.SPELL in ov.encode(t)][:60]
invented = ["Zorblat met Ezra at 7. Zorblat smiled at Ezra. Then Zorblat and Ezra ate 12 plums with Quillon.",
            "In 1999, Ezra paid 3 dollars for 12 eggs. Ezra gave the eggs to Mirabel. Mirabel thanked Ezra."]
texts = invented + with_oov
ids_eq = dec_eq = rejected = spelled = controls = 0
for index, t in enumerate(texts):
    # Frozen held-out documents contain a literal marker outside the
    # alphabet. The two invented documents must encode unchanged.
    literal = index >= len(invented)
    if ("<unk>" in t) != literal:
        raise AssertionError(f"literal marker membership at document {index}")
    a = ov.encode(t)
    spelled += a.count(ov.SPELL)
    try:
        b = model.encode(t)
    except qlm.block.UnsupportedCharacter as error:
        # Only the legacy literal unknown marker is intentionally outside
        # the alphabet. Keep its original ids for both decode comparisons.
        if not literal or str(error) != "character '<' outside spelling alphabet":
            raise
        rejected += 1
        clean = t.replace("<unk>", "zorblat")
        controls += model.encode(clean) == ov.encode(clean)
    else:
        ids_eq += a == b
        check("<unk>" not in t, "the native codec must refuse literal <unk>")
    dec_eq += ov.decode(a) == model.decode(a) and ov.decode(a[:-3]) == model.decode(a[:-3])
check(ids_eq == 2 and controls == rejected == 60 and dec_eq == len(texts) == 62 and spelled == 136,
      f"{len(texts)} documents ({spelled} spelled words): ids equal {ids_eq}, literal <unk> refused {rejected}, "
      f"supported controls equal {controls}, decoded text equal {dec_eq} (whole and cut inside the last word)")
report["text"] = {"documents": len(texts), "spelled_words": spelled, "ids_equal": ids_eq,
                  "literal_unk_refused": rejected, "supported_controls_equal": controls, "decoded_equal": dec_eq}


# 3a. the base model: the checkpoint's model sections against the research composition
worst = 0.0; nb = 0; tb = {"python": 0.0, "checkpoint": 0.0}
for t in held[:20]:
    ids = cand.encode(t)
    a, b = cand.session(len(ids) + 2), model.engine.story_session(len(ids) + 2, None)
    for x in ids:
        pa, pb = np.asarray(a.next_log_probs()), np.asarray(b.next_log_probs())
        worst = max(worst, float(np.abs(pa - pb).max())); tb["python"] += a.push(x); tb["checkpoint"] += b.push(x); nb += 1
check(worst == 0.0 and tb["python"] == tb["checkpoint"], f"base model from the checkpoint vs CandidateBackend(dv3-ro100k-engine): "
      f"20 documents, {nb} positions, max |diff| {worst:.1e}; bits {-tb['python'] / nb / np.log(2):.6f} both")
report["base"] = {"documents": 20, "positions": nb, "max_abs_diff": worst, "bits": -tb["python"] / nb / np.log(2)}


# 3b. the candidate composed from the checkpoint
stack = sec.composed()
worst = 0.0; npos = nsp = 0; tot = {"python": 0.0, "sections": 0.0}
docs = invented + with_oov[: max(0, args.docs - len(invented))]
for t in docs:
    ids = ov.encode(t)
    a, b = ov.session(len(ids) + 2), stack.session(model.engine, len(ids) + 2)
    for x in ids:
        pa, pb = np.asarray(a.next_log_probs()), b.next_log_probs()
        fa, fb = np.isfinite(pa), np.isfinite(pb)
        worst = np.inf if not np.array_equal(fa, fb) else max(worst, float(np.abs(pa[fa] - pb[fb]).max()))
        tot["python"] += pa[x]; tot["sections"] += pb[x]
        npos += 1; nsp += b.spelling
        a.push_unscored(x); b.push_unscored(x)
bits = {k: -v / npos / np.log(2) for k, v in tot.items()}
check(worst < 1e-4, f"ov-st-mix4em composed from the sections vs the research backend: {len(docs)} documents, {npos} positions "
      f"({nsp} spelling), max |diff| {worst:.2e}; bits/id {bits['python']:.6f} vs {bits['sections']:.6f}")
report["composed"] = {"documents": len(docs), "positions": npos, "spelling_positions": nsp, "max_abs_diff": worst, "bits_per_id": bits}

if args.out:
    json.dump(report, open(args.out, "w"), indent=1)
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
