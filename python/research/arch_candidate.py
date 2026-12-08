"""Build a native `qlm.transitional.Composition` from a q-lm-arch candidate's research artifacts.

This module READS research artifacts and hands data to the engine; it implements no inference.
The engine runs the whole stack natively (`qlm.transitional.ComposedSession`): the base model's story
session, the exact-context memory's log-linear mix, the mask evidence term, the slot memory with
its decision rules and learned read, and the open vocabulary.

Supported chain (the shape of the frozen candidates nr7-em and ov-st-mix4em), top to bottom:
    [numread (v6/numread.py: "numread", with the Boolean read of v6/boolread.py: "bool_stats")] ->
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
- character n-gram: openvocab's table file (arch031-charngram-o{order}-skip{skip}.npz);
- the computation reads (nr7-em): the selector θ/W (numop.load_model), the gate counts (the spec's
  stats and bool_stats pickles, via arch_gates), the answer table (bool_stats "tab"), the quantity
  lexicon (numop.NUMERAL and numop's parse rules as data), the embedding rows of the comparison
  (boolread._emb) with τ 0.4, and the derivation policy: numop's own scorer (numop_policy), a
  Python callable the engine calls per read.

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
from qlm import transitional as T

KEYS = {  # every key each level may carry (anything else is refused)
    "num": {"numread", "base_spec", "model", "stats", "lam_a", "lam_b", "min_lam", "beam", "depth", "bool_stats",
            "post_n"},
    "spell": {"spell", "base_spec", "lam", "half", "beta", "order", "max_len", "skip"},
    "state": {"ctx_state", "base_spec", "gamma", "rho", "k", "det_thr", "carry", "ent_by_class", "recency", "topic",
              "stats", "lam_a", "lam_b", "post_k", "lam_em", "beta", "consume"},
    "ent": {"base_spec", "g_new", "g_old"},
    "ngram": {"base_spec", "ngram", "order", "a", "b", "c", "loglin", "w"},
}


def _read(root, path):
    return json.load(open(path if os.path.isabs(path) else os.path.join(root, path)))


def chain(root, spec_path):
    """The candidate's specs, top to bottom: {["num"], "spell", "state", "ent", "ngram", "base"} (checked)."""
    out, s = {}, _read(root, spec_path)
    if "numread" in s:
        extra = set(s) - KEYS["num"]
        if extra:
            raise ValueError(f"num: unsupported options {sorted(extra)}")
        out["num"] = s
        s = _read(root, s["base_spec"])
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
        "top": [numeric_config(specs["num"])] if "num" in specs else [],
    }


# The reference's fixed rules, as data (v6/numread.py, v6/numop.py, v6/boolread.py):
OPS = ["ADD", "SUB", "MUL", "DIV"]  # numop.OPS
CAP = "1000000000"  # |v| <= 1e9: numop's bound on depth >= 2 results, and numread.fmt's on said values
ALU = dict(result_bits=4096, work_bits=1 << 16)  # generous: no reference result comes near them
TAU = 0.4  # boolread.status


def numeric_config(n):
    """The computation reads' stage (the JSON form of qlm_block::compose::NumericReadConfig)."""
    return {
        "kind": "numeric_read", "ops": OPS, "depth": int(n.get("depth", 2)), "beam": int(n.get("beam", 20)),
        "max_abs": CAP, "bound_from": 2, **ALU, "said_max_abs": CAP, "said_max_places": 0,
        "min_lam": repr(float(n.get("min_lam", 0.05))), "post_n": repr(float(n.get("post_n", 0))), "sign": "-",
        # numop.TOK: \$?\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+|[^\sa-z\d] on the lower-cased text
        "prefixes": ["$"], "group_sep": ",", "group_len": 3, "decimal_sep": ".",
        # numread.qtype / boolread.question_ids: the latest "?" and the delimiters before it
        "question_delimiters": [".", "?", "!", ":", "\n"], "question_mark": "?",
        "value_key": {"question_words": 2, "empty_as_none": False},
        "bool_key": {"question_words": 1, "empty_as_none": True},
        "end_word": "\n",
    }


def numeric_data(root, specs, words, mk):
    """The computation reads' data, from the research artifacts (numop, the gate and answer tables, the embedding)."""
    from fractions import Fraction
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import arch_gates as G
    import boolread as BR
    import numop
    n = specs["num"]
    a, b, min_lam = float(n.get("lam_a", 0.1)), float(n.get("lam_b", 4.0)), float(n.get("min_lam", 0.05))
    p = lambda x: x if os.path.isabs(x) else os.path.join(root, x)  # noqa: E731
    cwd = os.getcwd(); os.chdir(root)
    try:
        theta, W = numop.load_model(n["model"])
        emb = np.ascontiguousarray(BR._emb())
    finally:
        os.chdir(cwd)
    out = dict(
        quantity_lexicon=T.QuantityLexicon(  # numop.parse's lexicons and rules
            number_words={w: str(Fraction(v)) for w, v in numop.NUMERAL.items()}, max_chars=400, prefixes=["$"],
            scale_after={"%": "1/100", "percent": "1/100"}, sentence_end=[".", "?", "!"], question_end=["?"],
            not_in_question=["half", "double", "twice", "triple"], frame_labels=["question", "q"], label_sep=":",
            frame_window=200),
        value_gate=G.load_gate(pickle.load(open(p(n["stats"]), "rb")), G.num_key, 4, words, a, b, min_lam))
    if n.get("bool_stats"):
        bs = pickle.load(open(p(n["bool_stats"]), "rb"))
        out.update(
            bool_gate=G.load_gate(bs, G.bool_key, 3, words, a, b, min_lam),
            comparison=T.Comparison(emb, np.ascontiguousarray(mk["content"], dtype=bool), tau=TAU, normalize=False),
            answer_table=T.AnswerTable({k: {w: float(c) for w, c in v.items()} for k, v in bs["tab"].items()
                                          if k is not None}, smoothing=0.5))
    return out, (theta, W)


def read_policy(theta, W):
    """The derivation policy factory: frame text -> numop's scorer over that frame's records."""
    import numop
    from numop_policy import numop_policy
    return lambda text: numop_policy(numop.Doc(text), theta, W)


class Candidate:
    """The engine's composition of a candidate: `session(max_tokens)` starts a document."""

    def __init__(self, composition, engine, model, specs, masks, policy=None, words=None):
        self.composition, self.engine, self.model, self.specs, self.masks = composition, engine, model, specs, masks
        self.policy = policy  # the numeric read's derivation policy factory, if any
        self.words = words  # the base words in id order (with the numeric read)

    def session(self, max_tokens):
        return self.composition.session(self.engine, max_tokens, read_policy=self.policy)


def load(root, spec_path, check=True, built=None):
    """The candidate's composition; `built` = (model, engine) of engine_candidate.build if already built."""
    root = os.path.abspath(root)
    specs = chain(root, spec_path)
    v6 = os.path.join(root, "v6")
    if v6 not in sys.path:
        sys.path.insert(0, v6)
    if built is None:
        import engine_candidate
        model, engine, _ = engine_candidate.build(specs["ngram"]["base_spec"], check)
    else:
        model, engine = built
    mk = masks(root, model, specs)
    V1 = model.END + 1
    p = lambda x: x if os.path.isabs(x) else os.path.join(root, x)  # noqa: E731
    z = np.load(p(specs["ngram"]["ngram"]))
    if int(z["V"]) != V1:
        raise ValueError(f"KN5 tables over {int(z['V'])} ids, the model has {V1}")
    exact = T.ExactMemory.from_tables(
        V1, [(z[f"c{k}"].astype(np.uint64), z[f"w{k}"].astype(np.int64), z[f"n{k}"].astype(np.int64)) for k in range(1, 6)],
        discount=0.75, floor=0.01)  # v6/ngram5.py's D and unigram floor
    st = specs["state"]
    stats = pickle.load(open(p(st["stats"]), "rb"))
    tables = T.SlotTables(2, stats["n"], stats["hit"], stats["cls"], stats.get("post", {}),
                            a=float(st.get("lam_a", 0.5)), b=float(st.get("lam_b", 2.0)), n_classes=int(st["k"]),
                            post_k=float(st.get("post_k", 0.0)), beta=float(st.get("beta", 0.0)),
                            lam=stats.get("lam_em") if st.get("lam_em") else None)
    sp = specs["spell"]
    order, skip = int(sp.get("order", 5)), int(sp.get("skip", 1000))
    voc = T.SpellVocab(V1, model.index["<unk>"], mk["symbols"], mk["fallback"])
    zc = np.load(os.path.join(root, f"runs/explore/arch031-charngram-o{order}-skip{skip}.npz"), allow_pickle=True)
    ngram = T.CharNgram.from_tables(order, voc, {str(k): np.asarray(c, np.float64) for k, c in zip(zc["ctx"], zc["cnt"])})
    extra, policy = {}, None
    if "num" in specs:
        # the base words in id order; the end token has no word (the word stream reads it as "\n")
        words = [w for w, _ in sorted(((w, i) for w, i in model.index.items() if i < V1), key=lambda x: x[1])]
        if [model.index[w] for w in words] != list(range(V1 - 1)) or model.END != V1 - 1:
            raise ValueError("the base vocabulary's words do not cover its ids once each, the end token last")
        words.append("\n")
        extra, (theta, W) = numeric_data(root, specs, words[:-1], mk)
        extra["words"] = words
        policy = read_policy(theta, W)
    comp = T.Composition(config(specs, model, mk), V1, exact=exact, evidence_mask=mk["names"],
                           slot_of=mk["slot_of"], slot_value=mk["content"], slot_addressable=mk["entity"],
                           slot_tables=tables, char_ngram=ngram, **extra)
    return Candidate(comp, engine, model, specs, mk, policy, extra.get("words"))
