"""The research selector of q-lm-arch v6/numop.py as an engine selection policy (qlm.derive).

The engine enumerates and executes the derivations; this adapter scores them with numop's own
features and its unchanged scorer Doc.score (θ·φ + Σ W·svec). It is research-layer code: the
features (operation and word conjunctions, word classes, units, the question entity) stay here.

Depth 0 and 1 features are numop's own (Doc.candidates); a depth-k item's features are those of
numop's Doc.extend for the same structure (the item it extends, the operation, the record and the
order), built with numop's helper functions as in its frozen revision (fec6c71).
"""
import itertools

import numop

SYM = {"ADD": "+", "SUB": "-", "MUL": "*", "DIV": "/"}


def numop_policy(doc, theta, W):
    """A callable policy(level, items) -> scores for qlm.derive over the records of `doc`."""
    R = doc.recs
    c0, d1 = doc.candidates()
    by_pair, j = {}, 0
    for i, k in itertools.permutations(range(len(R)), 2):  # numop's own d1 order (division by zero skipped)
        for op in numop.OPS:
            if numop.apply(op, R[i]["v"], R[k]["v"]) is None:
                continue
            by_pair[i, k, op] = d1[j]
            j += 1
    store = []  # per derivation index: (features, dense keys, used records, last sentence)

    def policy(level, items):
        out = []
        for op, operands, _text, v, _used, _last in items:
            if level == 0:
                _, f, dk = c0[operands[0][1]]
                store.append((f, dk, {operands[0][1]}, R[operands[0][1]]["s"]))
            elif level == 1:
                _, f, dk, used, s1 = by_pair[operands[0][1], operands[1][1], SYM[op]]
                store.append((f, dk, used, s1))
            else:
                first = operands[0][0] == "d"
                pj, k = (operands[0][1], operands[1][1]) if first else (operands[1][1], operands[0][1])
                f1, dk1, used, s1 = store[pj]
                c, o = R[k], SYM[op]
                role = "b" if first else "a"
                f = (f1 + [numop._h("d%d" % level), numop._h("ord2", o, first, k > max(used))] + doc.op_feats(o, role, c["s"])
                     + doc.rec_feats(o, role, c) + [numop._h("chain", o, s1 <= c["s"])]
                     + numop.vfeats(v, level, len(R) - len(used) - 1, len(doc.sents) > 1))
                dk = dk1 + [(numop.BLOCK[o, role], c["s"])]
                store.append((f, dk, used | {k}, max(s1, c["s"])))
            out.append(doc.score(theta, W, store[-1][0], store[-1][1]))
        return out

    return policy
