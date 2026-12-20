"""Write the checkpoint sections of a frozen research candidate onto its base engine checkpoint, and verify them.

The candidate is a q-lm-arch spec chain; the supported ones are nr7-em and ov-st-mix4em:

    nr7-em            computation reads (v6/numread.py, v6/boolread.py) -> section numeric_read; its derivation
                      policy (v6/numop.py's scorer) -> section read_policy (θ, W, numop's word tables; by name)
    ov-st-mix4em      open vocabulary (v6/openvocab.py)          -> section spell
    st-mix4em         contextual state (v6/state.py)              -> section slots (learned read, fitted λ)
    kn5qa-ent         entity terms (v6/entcons.py)                -> section mixture, mask term
    kn5qa-w0.3        KN5 count memory, log-linear (v6/ngram.py)  -> sections exact_memory + mixture.exact
    dv3-ro100k-engine the engine candidate (v6/engine_candidate.py)   -> model sections readout_refit, story_read,
                      interaction (and story_params if the spec replaces story coefficients), over its base checkpoint

The research backends are loaded unchanged and every table is taken from them (or from the files they read); the model
sections are built from the candidate's state, values and norm files exactly as engine_candidate.build composes them.
The composition sections are written from the engine's native composition of the candidate (python/research/
arch_candidate.py, parity-tested against the research stack by python/tests/test_compose_nr7.py): its data, the
composition section with the stage order, the exact memory's history prefix and the slot decision rules
(qlm_block::compose::SlotRules settings: pronoun, label and question ids), and the numeric read.
After writing, the checkpoint is reopened and every table is compared with its source, element for element.
provenance.dependencies is the frozen manifest of every file used (spec chain, data files, the base checkpoint's
manifest, the research code that read them, the candidates' FROZEN.sha256 manifests and every file they list, and this
writer), so the checkpoint id changes when any of them does.

    QLM_ARCH=<q-lm-arch checkout> python python/bin/qlm_write_sections.py OUT_DIR [--spec SPEC]   (QLM_ARCH required)
"""
import argparse, datetime, json, os, subprocess, sys

import numpy as np
import qlm

if not os.environ.get("QLM_ARCH"):  # engine code does not default to a research worktree
    sys.exit("QLM_ARCH is not set: set it to the q-lm-arch checkout (make sections passes ARCH=...)")
A = os.path.abspath(os.path.expanduser(os.environ["QLM_ARCH"]))
sys.path.insert(0, os.path.join(A, "v6"))

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--spec", default="docs/tables/explore/candidates/ov-st-mix4em.json")
args = ap.parse_args()
out = os.path.abspath(args.out)
os.chdir(A)
import openvocab as O  # noqa: E402
import engine_candidate as cand_mod  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research"))
import arch_candidate as AC  # noqa: E402

WRITER = "qlm python/bin/qlm_write_sections.py"


sha = qlm.observe.file_sha256  # the engine's file identity (the one checkpoints record)


def src(path):
    return {"path": os.path.relpath(os.path.join(A, path), A), "sha256": sha(os.path.join(A, path))}


def research_commit():
    r = lambda *a: subprocess.run(["git", "-C", A, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"repo": "q-lm-arch", "commit": r("rev-parse", "HEAD"), "branch": r("rev-parse", "--abbrev-ref", "HEAD")}


# --- the chain, loaded by the research code
top = json.load(open(args.spec))
num = top if top.get("numread") else None
ov_spec = num["base_spec"] if num else args.spec
ov = O.OVBackend(ov_spec)
st, chain = ov.inner, [ov_spec, ov.spec["base_spec"]]
ent = st.inner; chain.append(st.spec["base_spec"])
mix = ent.inner; chain.append(ent.spec["base_spec"])
cand = mix.inner; chain.append(mix.spec["base_spec"])
assert type(st).__name__ == "StateBackend" and type(ent).__name__ == "EntBackend"
assert type(mix).__name__ == "NgramMixBackend" and type(cand).__name__ == "CandidateBackend", "unsupported chain"
END = cand.END; V1 = END + 1
assert ov.V == V1 and st.n_vocab == V1
if num:
    chain.insert(0, args.spec)
spec_sources = [src(p) for p in chain]
OFF = 1 if num else 0  # chain[OFF] is the open-vocabulary level
research = research_commit()

# exact memory + its log-linear composition (v6/ngram.py loglin branch, v6/ngram5.py tables: D 0.75, floor 0.01)
ms = mix.spec
assert ms.get("order") == 5 and ms.get("loglin") and not ms.get("poe") and not ms.get("keep_copy"), ms
assert float(ms.get("w_unseen", 1.0)) == 1.0 and not any(float(ms.get(k, 0.0)) for k in "def"), ms
z = np.load(ms["ngram"])
assert int(z["V"]) == V1
w = float(ms["w"]); k_base = float(ms.get("kq_override", 1 - w))
# mask term (v6/entcons.py: on after the first sentence end; seen = tokens pushed)
assert not float(ent.spec.get("g_char", 0.0))
names = np.asarray(ent.names[:V1], bool)
assert len(names) == V1

# slots (v6/state.py; as python/tests/test_slot_state.py builds them)
assert st.stats is not None and not st.gamma, "the learned read"
cls = np.zeros(V1, np.int64); n = min(V1, len(st.cls)); cls[:n] = st.cls[:n]
s = st.stats

# spell (v6/openvocab.py)
ng_file = f"runs/explore/arch031-charngram-o{ov.order}-skip{ov.skip}.npz"

# model sections: the dv3 composition of the base (v6/engine_candidate.py build: readout W, story read, INT block)
cs = cand.spec
zs = np.load(cs["state"]); stt = {k: zs[k] for k in zs.files}
assert not np.any(stt.get("T", 0)) and not ("C" in stt and np.any(stt["C"])), "transitions / contextual keys"
assert not np.any(stt.get("G1", 0)) and not np.any(stt.get("G2", 0)), "mention links"
c_ = np.ascontiguousarray
VP = c_(np.load(cs["values"]).reshape(V1 + 1, -1))
nrm = np.load(cs["norm"])
story_read = qlm.learn.StoryRead(VP, c_(stt["Q"]), c_(stt["K"]), int(stt["win"]), value_maps=c_(stt["M"]),
                           query_bias=c_(stt["U"]), bias=c_(stt["beta"]))
DS, DO = 192, 128  # engine_candidate.DS, DO
assert (DS, DO) == (cand_mod.DS, cand_mod.DO)
xi = stt["INT"]; mi = len(xi) // (2 * DS + DO)
interaction = qlm.learn.Interaction(c_(xi[:DS * mi].reshape(DS, mi)), c_(xi[DS * mi:2 * DS * mi].reshape(DS, mi)),
                              c_(xi[2 * DS * mi:].reshape(mi, DO)), c_(nrm["mu"]), c_(nrm["sd"]))
readout_w = c_(stt["W"])
story_params = None
if cs.get("story"):
    story_params = dict(cand.model.engine.story()["params"]); story_params.update(cs["story"])

common = {"writer": WRITER, "research": research, "candidate": os.path.basename(args.spec)[:-5], "spec_chain": spec_sources}
prov = {
    "exact_memory": dict(common, sources=[src(ms["ngram"])], reference="v6/ngram5.py (NGram5: D 0.75, unigram floor 0.01)"),
    "mixture": dict(common, sources=[src(chain[OFF + 3]), src(chain[OFF + 2])],
                    reference="v6/ngram.py loglin (k_base = 1 - w, floor 1e-30); v6/entcons.py (name mask: entcons.name_mask)"),
    "slots": dict(common, sources=[src(st.spec["stats"])],
                  reference="v6/state.py (masks and classes computed by StateBackend; tables from the stats pickle)",
                  masks_from={k: repr(st.spec[k]) for k in ("k", "det_thr", "ent_by_class") if k in st.spec}),
    "spell": dict(common, sources=[src(ng_file)], reference="v6/openvocab.py (alphabet a-z 0-9, fallback ?)"),
    "composition": dict(common, sources=[src(chain[0])],
                        reference="v6/openvocab.py, v6/state.py, v6/entcons.py, v6/ngram.py" + (", v6/numread.py" if num else ""),
                        exact_prefix="the end token (v6/ngram.py: the context starts as after a sentence)",
                        slot_rules="qlm_block::compose::SlotRules settings: pronouns = v6/state.PRONOUNS ids in the "
                                   "vocabulary, label ':' and question '?' ids, topic = the state spec's topic flag, "
                                   "max_versions = the candidate's declared version budget"),
    "readout_refit": dict(common, sources=[src(cs["state"])], reference="v6/engine_candidate.py build (state W; v6/bnd005.py refit)"),
    "story_read": dict(common, sources=[src(cs["state"]), src(cs["values"])],
                       reference="v6/engine_candidate.py build (Q, K, M, U, beta, win of the state; values VP)"),
    "interaction": dict(common, sources=[src(cs["state"]), src(cs["norm"])],
                        reference="v6/engine_candidate.py build (INT split into P, R, O at DS 192, DO 128; norm mu, sd)"),
}
if story_params is not None:
    prov["story_params"] = dict(common, sources=[src(chain[OFF + 4])], reference="v6/engine_candidate.py build (spec story)")
RESEARCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research")
QSRC = lambda f: {"path": f"qlm:python/research/{f}", "sha256": sha(os.path.join(RESEARCH, f))}  # noqa: E731
policy = None
if num:
    import numop_policy as NP
    vocab = [w for w, _ in sorted(((w, i) for w, i in cand.model.index.items() if i < END), key=lambda x: x[1])]
    policy = {"name": NP.NAME, "description": NP.DESCRIPTION, "params": NP.params(num["model"], vocab)}
    prov["numeric_read"] = dict(common, sources=[src(num["stats"]), src(num["bool_stats"]), QSRC("arch_gates.py"),
                                                 QSRC("arch_candidate.py")],
                                reference="v6/numread.py (value read, gate arch043), v6/boolread.py (Boolean read, gate and "
                                          "answer table arch044, comparison rows boolread._emb, tau 0.4), v6/numop.py "
                                          "(numop.NUMERAL and parse rules as the quantity lexicon)")
    prov["read_policy"] = dict(common, sources=[src(num["model"]), src("runs/explore/arch039-vocab.json"),
                                                src("runs/explore/arch031-classes-k64.npy"),
                                                src("data/ts/embed-100000-svd-64.npz"), QSRC("numop_policy.py")],
                               reference="v6/numop.py load_model (theta, W) and its word tables (_classes, wemb)")
base = os.path.join(A, cand.spec["base"])
WRITER_FILE = os.path.abspath(__file__)


def frozen(path, seen):
    """Every file a candidate's FROZEN.sha256 manifest lists (manifests within it too), each checked against it."""
    seen.add(path)
    for line in open(os.path.join(A, path)):
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        p = p.strip()
        if sha(os.path.join(A, p)) != h:
            raise SystemExit(f"{p} differs from {path}")
        if p.endswith(".FROZEN.sha256") and p not in seen:
            frozen(p, seen)
        seen.add(p)
    return seen


manifests = set()
for p in chain[:OFF + 1]:
    f = p[:-5] + ".FROZEN.sha256"
    if os.path.exists(os.path.join(A, f)):
        frozen(f, manifests)
deps = sorted({p for p in chain} | {cs["state"], cs["values"], cs["norm"], ms["ngram"], st.spec["stats"], ng_file,
                                     os.path.join(cs["base"], "manifest.json"),
                                     *[f"v6/{m}.py" for m in ("engine_candidate", "openvocab", "state", "entcons", "ngram",
                                                              "ngram5", "onlinecopy")]} | manifests
              | ({num["model"], num["stats"], num["bool_stats"], "runs/explore/arch039-vocab.json",
                  "runs/explore/arch031-classes-k64.npy", "data/ts/embed-100000-svd-64.npz",
                  *[f"v6/{m}.py" for m in ("numop", "numread", "boolread")]} if num else set()))
dependencies = [src(p) for p in deps] + [{"path": "qlm:python/bin/qlm_write_sections.py", "sha256": sha(WRITER_FILE)}] + \
    [QSRC(f) for f in ("arch_candidate.py", "arch_gates.py") + (("numop_policy.py",) if num else ())]
# the engine's composition of the candidate (data from the research artifacts; its base is the one built above)
native = AC.load(A, os.path.join(A, args.spec), built=(cand.model, cand.engine))
STAGES = ["exact_memory", "mask_terms", "slots", "spell"] + (["numeric_read"] if num else [])
created = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
cid = qlm.block.write_sections(base, out, created, provenance=prov, compose=native.composition, spell_text="sentences/1",
                         readout_refit=readout_w, story_read=story_read, interaction=interaction,
                         story_params=story_params, dependencies=dependencies, read_policy=policy)
print(f"wrote {out}: checkpoint {cid} (base {cand.spec['base_checkpoint_id'][:12]}…)", flush=True)

# --- verify: reopen and compare every table with its source
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


sec = qlm.block.CheckpointSections(out)
check(sec.id == cid and sec.composition == STAGES, f"reopened: id and composition {STAGES}")
cc, nc = sec.config("composition"), native.composition.config
want_rules = {k: nc["stages"][2][k] for k in ("topic", "pronouns", "label", "question", "max_versions", "identity")}
check(cc["exact_prefix"] == nc["stages"][0]["prefix"] == [END] and cc["slot_rules"] == want_rules,
      f"composition: exact prefix [END], slot rules {want_rules}")
if num:
    check(sec.config("numeric_read")["read"] == nc["top"][0], "numeric_read: the read's configuration")
    rp = sec.read_policy()
    check(rp["name"] == policy["name"] and rp["description"] == policy["description"]
          and all(np.array_equal(rp["params"][k], v) for k, v in policy["params"].items()),
          f"read_policy {rp['name']}: description and parameters equal ({', '.join(f'{k} {v.shape}' for k, v in policy['params'].items())})")
    check(native.words[:-1] == vocab and native.words[-1] == "\n", "the word stream is the checkpoint vocabulary")
got = sec.exact_memory().tables()
rows = []
for k in range(1, 6):
    c, n_, cnt = got[k - 1]
    rows.append(len(c))
    check(np.array_equal(c, z[f"c{k}"].astype(np.uint64)) and np.array_equal(n_, z[f"w{k}"]) and np.array_equal(cnt, z[f"n{k}"]),
          f"exact memory order {k}: {len(c):,} rows equal to {ms['ngram']}")
cfg = sec.config("exact_memory")
check((cfg["discount"], cfg["floor"], cfg["order"], cfg["vocab"]) == ("0.75", "0.01", 5, V1), "exact memory parameters")
mc = sec.config("mixture")["exact"]
check(float(mc["w"]) == w and float(mc["k_base"]) == k_base and float(mc["floor"]) == 1e-30, "mixture: log-linear weights")
(m, gu, gs, ae), = sec.mask_term_data()
check(np.array_equal(m, names) and gu == float(ent.gn) and gs == float(ent.go) and ae == END, "mask term: name mask and weights")
so, sv, sa, se = sec.slot_data()
check(np.array_equal(so, cls) and np.array_equal(sv, np.asarray(st.content[:V1], bool)) and
      np.array_equal(sa, np.asarray(st.ent[:V1], bool)) and se == END, "slots: classes, value and addressable masks, end")
tn, th, tl, tc, tp = sec.slot_tables().tables()
check(tn == s["n"] and th == s["hit"] and tl == (s.get("lam_em") or {}) and tc == s["cls"] and tp == s["post"],
      f"slots: read tables equal to {st.spec['stats']} ({len(tn):,} n, {len(th):,} hit, {len(tl):,} fitted λ, "
      f"{len(tc):,} class entries, {len(tp):,} post entries)")
sc = sec.config("slots")
check((float(sc["recency"]), float(sc["rho"]), sc["carry"], sc["consume"]) == (st.recency, st.rho, st.carry, st.consume)
      and (float(sc["read"]["a"]), float(sc["read"]["b"]), sc["read"]["n_classes"], float(sc["read"]["post_k"]), float(sc["read"]["beta"]))
      == (st.lam_a, st.lam_b, st.n_cls, st.post_k, st.beta), "slots: parameters")
t2 = sec.char_ngram().tables()
check(set(t2) == set(ov.ng) and all(np.array_equal(t2[k], ov.ng[k]) for k in ov.ng), f"spell: character n-gram equal ({len(t2):,} contexts)")
pc = sec.config("spell")
check((pc["alphabet"], pc["fallback"], pc["unk"], pc["base"], float(pc["lam"]), float(pc["half"]), float(pc["beta"]), pc["max_len"], pc["order"])
      == (O.SYMS, len(O.CHARS), ov.unk, ov.V, ov.lam, ov.half, ov.beta, ov.max_len, ov.order), "spell: alphabet and parameters")

check(sec.model_sections == ["readout_refit", "story_read", "interaction"] + (["story_params"] if story_params else []),
      "model sections present")
check(np.array_equal(sec.readout_refit(), readout_w), f"readout_refit equal to {cs['state']} W {readout_w.shape}")
rc = sec.config("story_read")
check(rc == {"version": 1, "window": int(stt["win"]), "d": VP.shape[1], "din": stt["Q"].shape[0], "rank": stt["Q"].shape[1],
             "rows": V1 + 1, "distance": True}, f"story_read config {rc}")
ic = sec.config("interaction")
check(ic == {"version": 1, "din": DS, "rank": mi, "dout": DO, "at": 0}, f"interaction config {ic}")
check(sec.dependencies == sorted(dependencies, key=lambda d: d["path"]),
      f"dependency manifest ({len(dependencies)} files; FROZEN manifests {sorted(m for m in manifests if m.endswith('.sha256'))})")
# the model sections' arrays equal their sources, element for element
for name, want in [("story_read_values", VP), ("story_read_q", stt["Q"]), ("story_read_k", stt["K"]),
                   ("story_read_value_maps", stt["M"]), ("story_read_query_bias", stt["U"]), ("story_read_bias", stt["beta"]),
                   ("interaction_mu", nrm["mu"]), ("interaction_sd", nrm["sd"]),
                   ("interaction_p", xi[:DS * mi].reshape(DS, mi)), ("interaction_r", xi[DS * mi:2 * DS * mi].reshape(DS, mi)),
                   ("interaction_o", xi[2 * DS * mi:].reshape(mi, DO))]:
    check(np.array_equal(np.load(os.path.join(out, "arrays", name + ".npy")), want), f"{name} equal to its source")
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
base_size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(base) for f in fs)
print(f"checkpoint {cid}\nsize {size / 1e6:.1f} MB (base {base_size / 1e6:.1f} MB; exact memory rows {rows})")
print("FAIL" if fails else "PASS", len(fails), "failures")
sys.exit(1 if fails else 0)
