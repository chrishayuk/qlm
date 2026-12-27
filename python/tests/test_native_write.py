"""The native (format 3) checkpoint from Python: qlm.block.write_sections(None, out, created, native={...}, ...).

- A small model built from numpy arrays is written with no base, opens as format 3 with its policy block, identity
  hashes and model provenance, and names no base. Opened twice, it runs the same sentence to bit-identical
  log-probabilities, and they are finite.
- Refused, with nothing written: both base and native given, neither given, a legacy or undeclared config key, an
  incomplete policy block, a malformed hash, an unknown native key, a key the writer sets, and the arguments that
  edit a parent (replace, label).
- The admitted read (format 3 since 19 Dec): an exact memory fitted with qlm.learn.ExactMemory, composed log-linearly
  as the composition's only stage with its history starting at END, is written with no base, opens through the stable
  API (qlm.Model(path).session()), scores the same sequence bit-identically twice, and differs from the base model
  alone. A gated (linear) mixture, mask terms and a second stage are refused, with nothing written.

Run: python python/tests/test_native_write.py (prints PASS). Importing it runs nothing: other tests take the small
model from here (native, written).
"""
import json
import os
import shutil
import tempfile

import numpy as np
import qlm
from native_fit_reference import check_readout, check_reload
from qlm.block import open_checkpoint, write_sections
from qlm.learn import ExactMemory, native_readout, native_mixture

V, D, DQ = 6, 4, 3
Q1 = DQ + 1
POLICY_KEYS = ["search", "versions", "identity", "commit", "reweight", "wake", "retention"]
ENGINE = "c9c09c733f57f02dce696c392d7676f105fc29096f1d6823d17314a47733fcd1"
POPULATION = "a753a386eb4407a40fd7b1fb9f15e87443ffe78660e04d74a40f6ab5e585587f"
SOURCE = "3b1918968e63f92cdd8b7e0b8625d73867900bec9cc324ac34d384035f801c45"
CREATED = "2026-12-19T00:00:00Z"
SEQ = [0, 3, 1, 4, 2, V]  # END last (id V)


def native(words=None, **change):
    """The model's parts. WORDS: its vocabulary (w0 to w5 when not given); END's id is their number."""
    words = [f"w{i}" for i in range(V)] if words is None else list(words)
    v = len(words)
    rng = np.random.default_rng(7)
    ein = rng.standard_normal((v + 2, D))
    ein[v] = 0.0  # END's row
    eq1 = np.hstack([ein[:, :DQ] / np.linalg.norm(ein[:, :DQ], axis=1, keepdims=True).clip(1e-12),
                     np.ones((v + 2, 1))])
    din = D * 2  # the current word's block and the attended block (no memory)
    arrays = {
        "ein": ein,
        "eq1": eq1,
        "m": 2.0 * rng.random((Q1, Q1)) + 0.3,
        "bb": rng.standard_normal(4),
        "w": rng.standard_normal((din + 1, v + 1)),
    }
    config = {"arm": "F1", "d": D, "dq": DQ, "top": 4, "bands": [1, 3, 7], "soft": 4, "use_att": True,
              "use_memory": False, "memory_semantics": 2,
              # the engine's AttentionConfig::to_json form of legacy(top=4)
              "attention": {"selection": "positive_top_k", "k": 4, "weighting": "damped", "temp": None,
                            "self": False, "start": False, "window": None}}
    n = {
        "vocab": words,
        "arrays": arrays,
        "ints": {},
        "config": config,
        "model_provenance": {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]},
        "policies": {k: None for k in POLICY_KEYS},
        "hashes": {"engine": ENGINE, "population": POPULATION},
    }
    n.update(change)
    return n


fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


def refused(what, f):
    try:
        f()
    except ValueError as e:
        check(True, f"refused: {what} ({str(e)[:90]})")
        return
    check(False, f"refused: {what}")


def written(folder, name="model", **change):
    """Write the model into a new directory NAME of FOLDER, for another test that needs a model; its path."""
    out = os.path.join(folder, name)
    write_sections(None, out, CREATED, provenance={}, native=native(**change))
    return out


def composed(folder, words, name="composed"):
    """Write the model over WORDS with an exact memory, mixed log-linearly, as its composition's only stage (the one
    composition a native checkpoint written from Python admits), for another test of a composed session; its path.
    The memory's counts are synthetic."""
    v = len(words)
    stream = np.array([(i * 7 + i // 3) % (v + 1) for i in range(600)], np.int64)
    memory = ExactMemory(stream, v + 1, order=3, discount=0.75, floor=0.01)
    mixture = {"exact": {"kind": "log_linear", "k_base": 0.65, "w": 0.35, "floor": 1e-30}, "mask_terms": []}
    source = {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]}
    out = os.path.join(folder, name)
    write_sections(None, out, CREATED, provenance={k: source for k in ("exact_memory", "mixture", "composition")},
                   native=native(words), exact=memory, exact_prefix=[v], mixture=mixture,
                   composition=["exact_memory"])
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="qlm-native-")
    try:
        out = os.path.join(tmp, "n0a")
        n = native()
        cid = write_sections(None, out, CREATED, provenance={}, native=n)
        man = json.load(open(os.path.join(out, "manifest.json")))
        check(man["format_version"] == 3, "format version 3")
        check(man["checkpoint_id"] == cid, "id returned")
        check(man["config"]["policies"] == n["policies"], "policy block recorded")
        h = man["provenance"]["hashes"]
        check(h["engine"] == ENGINE and h["population"] == POPULATION and len(h["config"]) == 64, "identity hashes")
        check(man["provenance"]["model"] == n["model_provenance"], "model provenance")
        # Rust names the entry point. No argument reaches it, so this route cannot pass for the command.
        binding, command = "qlm.block.write_sections", "qlm fit"
        check(man["provenance"]["entry_point"] == binding, "entry point stamped")
        claim = dict(n["model_provenance"], writer=command, entry_point=command)
        claimed = os.path.join(tmp, "claimed")
        write_sections(None, claimed, CREATED, provenance={}, native=native(model_provenance=claim))
        check(json.load(open(os.path.join(claimed, "manifest.json")))["provenance"]["entry_point"] == binding,
              "a claimed entry point is not taken")
        check("sections_base" not in man["provenance"] and "derived_from" not in man["provenance"], "no base named")
        m1, s1 = open_checkpoint(out)
        m2, _ = open_checkpoint(out)
        a, b = m1.run(SEQ)["logp"], m2.run(SEQ)["logp"]
        check(np.array_equal(np.asarray(a).view(np.uint64), np.asarray(b).view(np.uint64)), "bit-identical reruns")
        check(bool(np.all(np.isfinite(a))), "finite log-probabilities")
        check(s1 is None, "a language-only checkpoint has no sections")

        bad = os.path.join(tmp, "bad")
        refused("base and native", lambda: write_sections(out, bad, CREATED, provenance={}, native=native()))
        refused("neither", lambda: write_sections(None, bad, CREATED, provenance={}))
        for k in ("use_ffn", "role"):
            c = dict(native()["config"]); c[k] = False
            refused(f"legacy key {k}", lambda c=c: write_sections(None, bad, CREATED, provenance={}, native=native(config=c)))
        for k in ("attention", "memory_semantics", "use_memory"):
            c = dict(native()["config"]); c.pop(k)
            refused(f"undeclared key {k}", lambda c=c: write_sections(None, bad, CREATED, provenance={}, native=native(config=c)))
        pol = {k: None for k in POLICY_KEYS[:-1]}
        refused("incomplete policy block", lambda: write_sections(None, bad, CREATED, provenance={}, native=native(policies=pol)))
        refused("malformed hash", lambda: write_sections(None, bad, CREATED, provenance={},
                                                         native=native(hashes={"engine": "abc", "population": POPULATION})))
        nn = native(); nn["shortcut"] = 1
        refused("unknown native key", lambda: write_sections(None, bad, CREATED, provenance={}, native=nn))
        section = {"entry_point": {"writer": command, "sources": []}}
        refused("an entry point as a section", lambda: write_sections(None, bad, CREATED, provenance=section, native=native()))
        ne = dict(native(), entry_point=command)
        refused("a given entry point", lambda: write_sections(None, bad, CREATED, provenance={}, native=ne))
        c = dict(native()["config"]); c["requires"] = []
        refused("a key the writer sets", lambda: write_sections(None, bad, CREATED, provenance={}, native=native(config=c)))
        refused("replace", lambda: write_sections(None, bad, CREATED, provenance={}, native=native(), replace=True))
        refused("label", lambda: write_sections(None, bad, CREATED, provenance={}, native=native(), label="x"))
        check(not os.path.exists(bad), "no refusal wrote anything")

        # the admitted read: an exact memory composed log-linearly, the composition's only stage
        stream = np.array([(i * 7 + i // 3) % (V + 1) for i in range(600)], np.int64)
        docs = ExactMemory.from_documents([[1, 2], [0, 1, 3], [0, 1, 3]], 4, order=3, discount=0.75, floor=0.01)
        assert list(docs.rows) == [4, 1, 1]
        assert abs(docs.dist([1]).sum() - 1.) < 1e-12
        # Synthetic contracts only. Verify the fitted head against the independent
        # array reference and check the exact objective against an ordinary session.
        limits = dict(positions=20, values=1000, iterations=100, trials=30, memory=5, ftol=1e-10, gtol=1e-7,
                      at_limit="fail")
        parts = native()
        train = [[[0, 1], [2, 3]], [[2, 1, 4]]]
        holdout = [[[1, 4, 0]]]
        refused("pre-existing readout", lambda: native_readout(parts, train, [.1, .1], limits))
        del parts["arrays"]["w"]
        weights, info = native_readout(parts, train, [.1, .1], limits)
        check_readout(m1, train, V, weights, info, check)
        sample = ExactMemory.from_documents([[V, 0, 1, V, 2, 3, V], [V, 2, 1, 4, V]], V + 1,
                                            order=3, discount=.75, floor=.01)
        estimate, validation = native_mixture(m1, sample, train, holdout, [1., 0.], 1e-30, [V], limits)
        for report in (info, estimate):
            check(report["criterion"] in ("gtol", "ftol") and np.isfinite(report["gradient_inf"])
                  and report["gradient_inf"] >= 0, "reported convergence criterion and final gradient")
            if report["criterion"] == "gtol":
                check(report["gradient_inf"] <= limits["gtol"], "gradient tolerance met")
        check(estimate["positions"] == 10 and validation["positions"] == 4, "fit and validation stay separate")
        undeclared = {k: v for k, v in limits.items() if k != "at_limit"}
        refused("undeclared at_limit", lambda: native_readout(parts, train, [.1, .1], undeclared))
        refused("graph row budget", lambda: native_readout(parts, train, [.1, .1], dict(limits, positions=9)))
        mem = ExactMemory(stream, V + 1, order=3, discount=0.75, floor=0.01)
        mix = {"exact": {"kind": "log_linear", "k_base": 0.65, "w": 0.35, "floor": 1e-30}, "mask_terms": []}
        prov = {k: {"writer": "test_native_write", "sources": [{"path": "readout-a1.txt", "sha256": SOURCE}]}
                for k in ("exact_memory", "mixture", "composition")}

        fitted = os.path.join(tmp, "fitted")
        fitted_mix = {"exact": dict(mix["exact"], k_base=estimate["k_base"], w=estimate["w"]), "mask_terms": []}
        write_sections(None, fitted, CREATED, provenance=prov, native=native(), exact=sample, exact_prefix=[V],
                       mixture=fitted_mix, composition=["exact_memory"])
        for corpus, report in ((train, estimate), (holdout, validation)):
            check_reload(fitted, corpus, V, report, check)

        def with_exact(path, mixture=mix, composition=("exact_memory",)):
            return write_sections(None, path, CREATED, provenance=prov, native=native(), exact=mem, exact_prefix=[V],
                                  mixture=mixture, composition=list(composition))

        n0b = os.path.join(tmp, "n0b")
        with_exact(n0b)
        man = json.load(open(os.path.join(n0b, "manifest.json")))
        check(man["format_version"] == 3, "exact: format version 3")
        check(sorted(man["config"]["requires"]) == ["composition/1", "exact-memory/1", "mixture/1"], "exact: features")
        check(man["config"]["composition"]["exact_prefix"] == [V], "exact: the history starts at END")

        def scored(path):
            sess = qlm.Model(path).session()
            return np.array([sess.push(t) for t in SEQ])

        x, y = scored(n0b), scored(n0b)
        check(np.array_equal(x.view(np.uint64), y.view(np.uint64)), "exact: bit-identical reruns")
        check(bool(np.all(np.isfinite(x))), "exact: finite log-probabilities")
        base = np.asarray(open_checkpoint(out)[0].run(SEQ)["logp"])
        check(not np.array_equal(x[: len(base)], base[: len(x)]), "exact: the memory is read (not the base alone)")
        gated = {"exact": {"kind": "linear", "floor": 1e-30, "bias": -1.0, "coef": [0.5], "features": ["log_total:2"]},
                 "mask_terms": []}
        refused("exact: a gated mixture", lambda: with_exact(bad, mixture=gated))
        refused("exact: a second stage", lambda: with_exact(bad, composition=("exact_memory", "spell")))
        check(not os.path.exists(bad), "exact: no refusal wrote anything")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("FAIL" if fails else "PASS")
    raise SystemExit(1 if fails else 0)

if __name__ == "__main__":
    main()
