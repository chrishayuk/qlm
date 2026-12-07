"""Build a native `qlm.Composition` from a q-lm-arch candidate's research artifacts.

This module READS research artifacts and hands data to the engine; it implements no inference.
The engine runs the whole stack natively (`qlm.ComposedSession`): the base model's story
session, the exact-context memory's log-linear mix, the mask evidence term, the slot memory with
its decision rules and learned read, and the open vocabulary.

Supported chain (the shape of the frozen candidate ov-st-mix4em), top to bottom:
    openvocab (v6/openvocab.py: "spell") -> state (v6/state.py: "ctx_state", learned read)
    -> entcons (v6/entcons.py: "g_new") -> ngram mix (v6/ngram.py: "ngram", order 5, loglin)
    -> engine candidate (v6/engine_candidate.py: "base", "state", "values", "norm").
Any option outside that shape is refused rather than silently ignored.

What comes from where (all data; the rules that consume it are the engine's):
- base model: engine_candidate.build (the research layer's own loader, public engine API only);
- KN5 tables: the spec's npz (v6/ngram5.py layout);
- name mask: entcons.name_mask (corpus heuristic: share of occurrences after "named");
- entity / content masks, slot classes: state.entity_mask, state.classes, onlinecopy.frequent_ids
  and the StateBackend's composition of them (ent_by_class, content = not frequent, alphabetic);
- pronoun ids, the label (":") and question ("?") ids: state.PRONOUNS looked up in the index;
- read tables: the spec's stats pickle (n, hit, cls, post, lam_em);
- character n-gram: openvocab's table file (arch031-charngram-o{order}-skip{skip}.npz).

    import arch_candidate as AC
    cand = AC.load(ARCH_ROOT, "docs/tables/explore/candidates/ov-st-mix4em.json")
    s = cand.session(4096); s.push(...); s.next_log_probs()
"""
import json
import os
import pickle
import sys
import types

import numpy as np
import qlm

KEYS = {  # every key each level may carry (anything else is refused)
    "spell": {"spell", "base_spec", "lam", "half", "beta", "order", "max_len", "skip"},
    "state": {"ctx_state", "base_spec", "gamma", "rho", "k", "det_thr", "carry", "ent_by_class", "recency", "topic",
              "stats", "lam_a", "lam_b", "post_k", "lam_em", "beta", "consume"},
    "ent": {"base_spec", "g_new", "g_old"},
    "ngram": {"base_spec", "ngram", "order", "a", "b", "c", "loglin", "w"},
}


def _read(root, path):
    return json.load(open(path if os.path.isabs(path) else os.path.join(root, path)))


def chain(root, spec_path):
    """The candidate's specs, top to bottom: {"spell", "state", "ent", "ngram", "base"} (checked)."""
    out, s = {}, _read(root, spec_path)
    for level, marker in (("spell", "spell"), ("state", "ctx_state"), ("ent", "g_new"), ("ngram", "ngram")):
        if marker not in s:
            raise ValueError(f"expected the {level} level ({marker!r}) in {sorted(s)}")
        extra = set(s) - KEYS[level]
        if extra:
            raise ValueError(f"{level}: unsupported options {sorted(extra)}")
        out[level] = s
        s = _read(root, s["base_spec"])
    if "base" not in s or "base_spec" in s:
        raise ValueError("expected an engine candidate spec at the bottom of the chain")
    out["base"] = s
    st, ng = out["state"], out["ngram"]
    if float(st["gamma"]) != 0.0 or "stats" not in st:
        raise ValueError("state: only the learned read (gamma 0, stats) is supported")
    if not ng.get("loglin") or int(ng.get("order", 4)) != 5:
        raise ValueError("ngram: only the order-5 log-linear mixture is supported")
    return out


def masks(root, model, specs):
    """The research layer's heuristic outputs, computed by its own functions."""
    v6 = os.path.join(root, "v6")
    if v6 not in sys.path:
        sys.path.insert(0, v6)
    cwd = os.getcwd(); os.chdir(root)
    try:
        import entcons
        import openvocab
        import state as S
        from onlinecopy import frequent_ids
        V1 = model.END + 1
        unk = model.index.get("<unk>")
        shim = types.SimpleNamespace(model=model, END=model.END, n_vocab=V1, unk=unk)
        st = specs["state"]
        names = entcons.name_mask(shim)
        cls = S.classes(int(st["k"]))
        ent = S.entity_mask(shim, float(st["det_thr"])).copy()
        freq = frequent_ids(shim, 150)
        if st.get("ent_by_class"):  # as StateBackend.__init__
            fq = np.zeros(V1, bool); fq[freq] = True
            n = min(len(cls), len(ent))
            for c in range(int(st["k"])):
                m = np.flatnonzero(cls[:n] == c)
                if len(m) and ent[m].mean() >= float(st["ent_by_class"]):
                    ent[m[~fq[m]]] = True
        content = np.ones(V1, bool); content[freq] = False; content[[unk, model.END]] = False
        alpha = np.zeros(V1, bool)
        for w, i in model.index.items():
            if i < V1 and w.isalpha():
                alpha[i] = True
        content &= alpha
        slot_of = np.zeros(V1, np.int64); n = min(V1, len(cls)); slot_of[:n] = cls[:n]
        ix = model.index
        return dict(names=np.asarray(names[:V1], bool), entity=np.asarray(ent[:V1], bool), content=content,
                    slot_of=slot_of, pronouns=[ix[w] for w in S.PRONOUNS if w in ix], label=ix.get(":"),
                    question=ix.get("?"), symbols=openvocab.SYMS, fallback=len(openvocab.CHARS))
    finally:
        os.chdir(cwd)


def config(specs, model, mk):
    """The composition's configuration (the JSON form of qlm_block::compose::ComposeConfig)."""
    st, ng, en, sp = specs["state"], specs["ngram"], specs["ent"], specs["spell"]
    w = float(ng["w"])
    return {
        "version": 1, "end": int(model.END), "unk": int(model.index["<unk>"]),
        "stages": [
            {"kind": "exact_log_linear", "k_base": repr(1.0 - w), "w": repr(w), "floor": "1e-30",
             "prefix": [int(model.END)]},
            {"kind": "mask_evidence", "g_new": repr(float(en["g_new"])), "g_old": repr(float(en["g_old"])),
             "after_segments": 1},
            {"kind": "slots", "recency": repr(float(st.get("recency", 0.0))), "rho": repr(float(st["rho"])),
             "carry": bool(st.get("carry", False)), "consume": bool(st.get("consume", False)),
             "topic": bool(st.get("topic", False)), "pronouns": [int(x) for x in mk["pronouns"]],
             "label": None if mk["label"] is None else int(mk["label"]),
             "question": None if mk["question"] is None else int(mk["question"])},
        ],
        "spell": {"symbols": mk["symbols"], "fallback": int(mk["fallback"]), "lam": repr(float(sp.get("lam", 0.9))),
                  "half": repr(float(sp.get("half", 1e9))), "beta": repr(float(sp.get("beta", 0.0))),
                  "max_len": int(sp.get("max_len", 24))},
    }


class Candidate:
    """The engine's composition of a candidate: `session(max_tokens)` starts a document."""

    def __init__(self, composition, engine, model, specs, masks):
        self.composition, self.engine, self.model, self.specs, self.masks = composition, engine, model, specs, masks

    def session(self, max_tokens):
        return self.composition.session(self.engine, max_tokens)


def load(root, spec_path, check=True):
    root = os.path.abspath(root)
    specs = chain(root, spec_path)
    v6 = os.path.join(root, "v6")
    if v6 not in sys.path:
        sys.path.insert(0, v6)
    import engine_candidate
    model, engine, _ = engine_candidate.build(specs["ngram"]["base_spec"], check)
    mk = masks(root, model, specs)
    V1 = model.END + 1
    p = lambda x: x if os.path.isabs(x) else os.path.join(root, x)  # noqa: E731
    z = np.load(p(specs["ngram"]["ngram"]))
    if int(z["V"]) != V1:
        raise ValueError(f"KN5 tables over {int(z['V'])} ids, the model has {V1}")
    exact = qlm.ExactMemory.from_tables(
        V1, [(z[f"c{k}"].astype(np.uint64), z[f"w{k}"].astype(np.int64), z[f"n{k}"].astype(np.int64)) for k in range(1, 6)],
        discount=0.75, floor=0.01)  # v6/ngram5.py's D and unigram floor
    st = specs["state"]
    stats = pickle.load(open(p(st["stats"]), "rb"))
    tables = qlm.SlotTables(2, stats["n"], stats["hit"], stats["cls"], stats.get("post", {}),
                            a=float(st.get("lam_a", 0.5)), b=float(st.get("lam_b", 2.0)), n_classes=int(st["k"]),
                            post_k=float(st.get("post_k", 0.0)), beta=float(st.get("beta", 0.0)),
                            lam=stats.get("lam_em") if st.get("lam_em") else None)
    sp = specs["spell"]
    order, skip = int(sp.get("order", 5)), int(sp.get("skip", 1000))
    voc = qlm.SpellVocab(V1, model.index["<unk>"], mk["symbols"], mk["fallback"])
    zc = np.load(os.path.join(root, f"runs/explore/arch031-charngram-o{order}-skip{skip}.npz"), allow_pickle=True)
    ngram = qlm.CharNgram.from_tables(order, voc, {str(k): np.asarray(c, np.float64) for k, c in zip(zc["ctx"], zc["cnt"])})
    comp = qlm.Composition(config(specs, model, mk), V1, exact=exact, evidence_mask=mk["names"],
                           slot_of=mk["slot_of"], slot_value=mk["content"], slot_addressable=mk["entity"],
                           slot_tables=tables, char_ngram=ngram)
    return Candidate(comp, engine, model, specs, mk)
