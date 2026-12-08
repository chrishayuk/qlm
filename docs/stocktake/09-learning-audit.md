# Learning-method audit: neural-network-free and backpropagation-free (2026-12-08)

## The constraint (your statement of 2026-12-08)

- No neural networks.
- No backpropagation through model layers.
- No dependency on differentiable end-to-end computation.
- Learning through statistics, inference, search, induction and composition.
- Learned structures that can be inspected and merged independently.

Mathematics such as matrix products, embeddings, softmax, SVD and statistical optimisation is allowed.

**Being entirely gradient-free is a stronger option, not yet adopted.**

AGENTS.md already allows "local attention credit through a frozen readout: the chain rule across one frozen stage". This
audit checks every learning procedure against that line.

## Learning procedures in the engine and the reference model

| procedure | where | method | derivatives? | through how many stages | verdict |
|---|---|---|---|---|---|
| PPMI/SVD embeddings, k-means classes | q-lm v2/v6 (Python) | counting, factorisation | no | – | statistical, gradient-free |
| HMM roles | `fit/hmm.rs` | Baum-Welch (EM, expected counts) | no | – | gradient-free |
| lift tables, PMI triggers, counted gates, KN5, exact memory | wgraph lift, story, exact, counted_gate | counting and smoothing | no | – | gradient-free |
| EM read weights (ARCH-038), operation selector by marginal likelihood (numop) | q-lm-arch v6 | EM / convex log-linear fit | the gradient of one convex objective | 0 (the model's own parameters) | statistical optimisation |
| signed decoder | wgraph decoder | Newton on a convex log-linear objective | yes, local | 0 | statistical optimisation |
| readout | `readout::linear` | penalised log-linear maximum likelihood (convex) | yes, local | 0 | statistical optimisation |
| value tables by graph walk | `fit/values` | convex objective per row, readout frozen | yes | 1 (frozen readout) | permitted (one frozen stage) |
| attention step | `fit/attention` | bilinear addressing parameters, credit through the frozen readout | yes | 1 | permitted (AGENTS.md) |
| read parameters, heads | `fit/reads` | linear in value tables, credit from the frozen readout | yes | 1 | permitted |
| story read | `fit/story_read` | value table, distance maps, softmax addressing (Q, K, U, β), credit from the frozen readout | yes | 1 frozen stage, plus the read's own softmax | permitted, at the edge: it differentiates through its own addressing softmax |
| **interaction block** | `fit/interact` | `o = ((sP) ⊙ (sR)) O`: learned projections P and R, a product, and an output map O | yes | **1–2: the frozen readout, and optionally on through the block into an upstream read** ("so an upstream read can be fitted with it downstream") | **needs review**: P, R and O form a learned factorised bilinear layer. When an upstream read is fitted through it, the chain rule crosses two stages |
| program acquisition, composition, merging | qlm-synth, qlm-program | exact search, CEGIS, content-addressed merging | no | – | gradient-free |
| semantic effects, GROUND learner | q-lm-mid | counting; log-linear over executed candidates | convex log-linear | 0 | statistical |
| verification | Lean, exact execution | proof, execution | no | – | – |

## Findings

1. **No procedure trains a multilayer network end to end, and none runs an activation hidden layer.** Every fit freezes
   everything except the part it fits.
2. **Derivatives through one frozen stage are used in four places:** attention, values, reads and the story read. They
   are local credit, as AGENTS.md permits. They are not gradient-free.
3. **The interaction block is the one mechanism that departs from the constraint.**
   - Its form is a learned low-rank bilinear transformation of the state. It has no activation, but it does have three
     learned matrices in sequence.
   - Its fit can pass credit through the block into an upstream read: two stages.
   - Its evidence (coherence-002): horizon 2.22 → 2.74; bits 4.1289 → 4.0489.
   - **Recommendation:**
     - mark the two-stage upstream fit as non-compliant and do not use it;
     - restate INT as an explicit interaction of named quantities, using selected feature conjunctions estimated by
       counting or convex fits, or replace it;
     - measure the cost against the frozen reference.
4. **Feasible gradient-free replacements, if you adopt the stronger option:**
   - attention: counted relevance (S2, `v5/s2.py`) or EM over addressing. S2 was 3.9555 against the attention route;
     the comparison would need re-running at the current scale;
   - story read: EM over which earlier sentence is addressed (a latent variable);
   - value tables: closed-form ridge per row (it is already convex, so the solution needs no gradient descent).

   Expected cost: attention carries most of the −0.16 bits gained at 100k, so replacing it is a research question, not
   a refactor.

## Proposed rule for the convergence

- **Allowed:**
  - counting and estimation;
  - factorisation;
  - EM and Bayesian inference;
  - convex fits of one component;
  - local credit through at most one frozen stage;
  - search, induction and composition.
- **Not allowed:**
  - chains of learned transformations fitted jointly;
  - credit across two or more stages;
  - learned projection stacks.

INT is the only current case to resolve. Everything new in the graph-native work (typed state, addressing contracts,
capability transformations) is gradient-free.
