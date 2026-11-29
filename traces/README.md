# Verified computation traces

Native traces from the engine's `Trace` level (`Graph.tracing`). Each is produced by
`python/bin/qlm_trace.py`, which records what one working-graph operation did at one
position. Each is verified in the same run against the Python reference (`q-lm`
`v4/wgraph.py`, TIE = "node"), and the result is recorded in the file
(`verified_against_reference`).

| file | what |
|---|---|
| `golden-find-not-read.json` | **FIND is not READ.** At the start of the sentence after "a girl named lily saw a cat .", the query is the sentence-end node (node 8). WG-001's learned (w, w) operation finds "named" at node 2 (lift 9.29). With value `w` it reads **named**; with value `succ` it reads **lily**. Identity decoding then predicts "named" (0.893) or "lily" (0.893). |
| `requested-input-the-girl-named.json` | The input first proposed for the video, "a girl named lily saw a cat . the girl named", traced at its last position. The learned table has no lift for (named, named), so the query "named" does **not** find the earlier "named": it finds the sentence end (node 8). Kept as the record of why the golden example uses the sentence-start position. |
| `*.vocab.jsonl` | The same traces in the explainer series' shared presentation vocabulary (address, read, write, decode), made by `python/bin/qlm_trace_vocab.py`. The native JSON is the source of truth. |

**Inspecting** a trace needs nothing but the JSON: every node, score, weight, value read,
written feature and decoder output is in the file, with the token text.

**Reproduce** (needs the research repo's `data-ts`, prepared by `q-lm/tools/ts_prep.py`; the
data files are identified by SHA-256 in each trace):

```
make build
QLM_RESEARCH=../esoteric/q-lm .venv/bin/python python/bin/qlm_trace.py --text "a girl named lily saw a cat ." --out traces/golden-find-not-read.json
python3 python/bin/qlm_trace_vocab.py traces/golden-find-not-read.json
```

The output is deterministic: sorted keys, no timestamps. A rerun at the same revisions is
byte-identical. **Reproduction needs `q-lm` at the research revision recorded in the trace
(recorded in the trace as `research_revision`), which is published in `chrishayuk/q-lm`.** It provides the Python reference (`v4/wgraph.py`
with `TIE`) and the data preparation.

**What these traces are, and are not:**
- **They are:** the engine's actual computation (the same lift table, passes and writes as
  scoring), recorded without changing it. A contract test checks that probabilities are
  bit-identical with tracing on.
- **They are not:** evidence that the operation is useful. Activity is not contribution:
  WG-001's (w, w) gain is measured by its ablations, not by a trace.
