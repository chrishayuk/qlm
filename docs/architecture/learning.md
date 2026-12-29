# Learning

How each part of QLM is learned. The constraint is in [principles.md](principles.md) §3. The audit of every
procedure is [`../stocktake/09-learning-audit.md`](../stocktake/09-learning-audit.md).

**Owner rule, 19 December 2026.** Rust owns every fit including vocabulary, loss,
optimisation, state construction and checkpoint assembly. The table records historical
implementations. Research-layer entries cannot feed a new candidate. See the
[Python register](python-debt.md) and [lifecycle rule](principles.md#rust-only-model-lifecycle).

**Status (2026-12-08):** [credit-audit.md](credit-audit.md) audits, at the level of the code, every place where credit
passes from one component back into another, classifies each place (A allowed, B transitional, C not allowed), and
plans the replacements. **One class-C fit is in the current references.** The dv3 story read was fitted through the
interaction block and the readout. Every candidate from dv3-ro100k-engine to nr7-em and cr1-em inherits it. The
public checkpoints bc and fr contain no class-C fit.

| what is learned | method | derivatives | where |
|---|---|---|---|
| embeddings, classes | counting, PPMI, SVD, k-means | none | `qlm_block::fit::embed` for PPMI and SVD, historical research layer for classes |
| contextual roles | Baum-Welch (EM); role projection by SVD | none | historical: removed from the engine on 26 December 2026 |
| lift tables, triggers, counted gates, n-gram memory | counting with smoothing | none | `qlm_block::state::lift`, `qlm_block` |
| readout, signed decoder | convex penalised log-linear fit (L-BFGS in the research layer over the engine's objective; Newton in the decoder) | local, one component | `qlm_block::readout::linear`, `qlm_block::state::decoder` |
| attention step | local credit through the **frozen** readout and the step's own softmax, alternating with the readout fit | chain rule across one frozen component: **transitional** (B) | historical: removed from the engine on 26 December 2026 |
| value tables, read parameters (head tables, context maps), the previous-sentence table | credit through the **frozen** readout; affine in their own parameters, so each fit is convex | chain rule across one frozen linear map: **transitional** (B-linear) | historical: removed from the engine on 26 December 2026 |
| story read | credit through the frozen readout, its own softmax and its own value maps | transitional (B) when fitted alone. **The reference fit (BND-005 dv3) also passed credit through the frozen interaction block: two components (C)** | historical: kernel removed from the engine on 26 December 2026; `q-lm-arch v6/bnd005.py` (the fit) |
| interaction block | P, R and O fitted jointly by credit through the frozen readout; its kernel also returns the credit of its input, for an upstream read | **transitional (B) for its own fit; two components (C) when an upstream read uses that credit, as dv3 did** | historical: removed from the engine on 26 December 2026 |
| read weights, derivation policies | EM / marginal likelihood (convex log-linear) | local | research layer |
| capabilities | exact program search, refinement, composition, merging | none | `qlm-synth`, `qlm-program` |
| semantic effects | acquisition: exact search for the smallest consistent hypothesis per role (Keep, Unknown, a term), checked by execution; role-binding weights: counting and log-linear fits over executed candidates | none (acquisition); local (binding) | `qlm_synth::effect` (acquisition); research layer (binding) |
| capability address | counted naive Bayes P(capability \| features) from the cycle's accepted chains or supplied traces (class A) | none | `qlm_block::capability_address` |

**Rules**
- A fit changes one part of the model graph with the rest frozen.
- Cross-component credit is transitional: no new mechanism may introduce it, and the existing uses are to be
  replaced by EM, counting or closed-form fits (see [principles.md](principles.md) §3 and the plan in
  [credit-audit.md](credit-audit.md)).
- The result of learning is a model-graph object (a table, a matrix, a capability, an effect). It can be inspected and
  attributed, and merged by content identity where that applies.
- Evaluation sets are never trained on. Candidates are frozen before scoring ([principles.md](principles.md) §4.7).
