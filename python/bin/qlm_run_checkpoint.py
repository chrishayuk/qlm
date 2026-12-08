"""Run a composed checkpoint on its own: ``qlm.load(CKPT).session()`` with the derivation policy its read_policy
section names, registered from one policy module. Made to run isolated (``python -I``, the research layer unreadable
but for the policy module): an audit hook records every file Python opens.

    python -I python/bin/qlm_run_checkpoint.py CKPT POLICY_MODULE DOCS.json OUT.json

DOCS.json: {"sets": {name: [[ids, prompt ids or null], ...]}, "greedy": n, "prompts": [text, ...]}. For every document,
the sha256 of the full distributions at every position (float64 bytes, in order), the total log-probability of its ids
and the value traces; for every prompt the greedy continuation (n ids); for every text prompt the model-level API's
``push_text`` / ``generate`` / ``trace``. OUT.json also lists the files opened. ``run_docs`` is the same procedure for
any session factory (python/tests/test_compose_checkpoint.py runs it on the research-built composition).
"""
import hashlib
import json
import sys

OPENED = []


def _hook(event, args):
    if event == "open" and args and isinstance(args[0], str):
        OPENED.append(args[0])


def trace_summary(tr):
    return [{"position": t["position"], "value": t["value"], "p_value": t["p_value"], "lam": t["lam"],
             "derivations": len(t["derivations"]), "top": t["top"]["expression"] if t["top"] else None}
            for t in tr]


def run_docs(make_session, sets, greedy):
    """{set: {"sha256", "logprob", "positions", "greedy": [ids], "traces": [...]}} for sessions of `make_session(n)`
    (a qlm.transitional.ComposedSession)."""
    import numpy as np
    out = {}
    for name, docs in sets.items():
        h, total, pos, gen, traces = hashlib.sha256(), 0.0, 0, [], []
        for ids, prompt in docs:
            s = make_session(len(ids) + 4)
            for t in ids:
                lp = np.asarray(s.next_log_probs(), dtype=np.float64)
                h.update(lp.tobytes())
                total += float(lp[t])
                s.push(int(t))
                pos += 1
            traces.append(trace_summary(s.trace()))
            if prompt is not None:
                g = make_session(len(prompt) + greedy + 4)
                for t in prompt:
                    g.push_unscored(int(t))
                gen.append([int(x) for x in g.greedy(greedy)])
        out[name] = {"sha256": h.hexdigest(), "logprob": total, "positions": pos, "greedy": gen, "traces": traces}
    return out


def main():
    ck, policy, docs_path, out_path = sys.argv[1:5]
    sys.dont_write_bytecode = True
    sys.addaudithook(_hook)
    import importlib.util

    import qlm
    from qlm.transitional import read_policies
    spec = importlib.util.spec_from_file_location("numop_policy", policy)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.register()
    docs = json.load(open(docs_path))
    model = qlm.load(ck)
    res = run_docs(lambda n: model.session(n)._s, docs["sets"], docs["greedy"])
    api = []
    for text in docs.get("prompts", []):
        s = model.session()
        s.push_text(text)
        api.append({"prompt": text, "generated": s.generate(max_tokens=20), "trace": trace_summary(s.trace())})
    json.dump({"checkpoint": model.id, "policies": read_policies(), "results": res, "api": api,
               "opened": sorted(set(OPENED))}, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
