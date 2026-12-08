# Credit audit: where learning passes derivatives between components (2026-12-08)

The rule is [principles.md](principles.md) §3, as tightened on 2026-12-08. Credit propagated backwards through another
component, even one frozen one, is transitional. No new mechanism may introduce it. Credit across two or more
components is not allowed. This document audits the code against that rule and gives a plan for each case. It changes
no code. [`../stocktake/09-learning-audit.md`](../stocktake/09-learning-audit.md) is the broader method audit; this
document is the derivative-level one.

Code paths are given as `crate/src/file.rs:line` in this repository, at the commit that adds this file. Research paths
are relative to the q-lm-arch research repository (`arch:`) or the q-lm repository (`qlm-v:`).

## Classes

| class | meaning | status under §3 |
|---|---|---|
| **A** | the gradient of one objective with respect to that objective's own parameters; everything it reads is fixed data | allowed |
| **B** | the loss is another component's (the frozen readout's), and the credit is carried back through that component into the fitted one | transitional |
| **C** | the credit crosses two or more other components, or two components are fitted jointly through each other | not allowed |

Two refinements are used below:
- **B-linear.** The fitted parameters enter the frozen readout's logits affinely, with everything else fixed, so the
  composite objective is a single convex penalised log-linear fit in those parameters. The frozen readout's weights
  act as a fixed design matrix. The chain rule passes through a fixed linear map and no other nonlinearity.
- **Own addressing.** The fit also differentiates through its own softmax over candidates. That is internal to the
  component, but it makes the objective non-convex.

## Summary

| procedure | gradient computed at | fitted | credit passes through | own softmax? | class | reference dependencies | clean alternative |
|---|---|---|---|---|---|---|---|
| readout | `qlm-block/src/readout/linear.rs:199,230,275,363` | W (and the tying strength β) | nothing | no (the loss's own) | A | every model | none needed |
| signed decoder | `qlm-wgraph/src/decoder.rs:137-195` (stats), `:292` (Newton) | θ per feature and bucket | nothing (features are fixed evidence) | no | A | S2-joint line (q-lm v5); not in the current references | none needed |
| HMM roles | `qlm-block/src/fit/hmm.rs:15` | π, A, E | nothing (Baum-Welch, no derivative) | – | A | fr, every reference from FR | none needed |
| attention step | `qlm-block/src/fit/attention.rs:416-488` (ds at `:457`); composed with the readout at `:516-522` | M, bb, qb | the frozen readout | **yes** | B | bc, fr, and every reference built on FR (all of them) | EM over the latent address; counted band prior |
| value tables (read graph) | `qlm-block/src/fit/values/objective.rs:28-42`, `values/row.rs:81-97` | value rows V | the frozen readout (W_R) | no | B-linear | GEN-003 infrastructure; the H2xL tables were fitted by the research twin (`arch:v6/gen003.py:176-187`) | reclassify as A (decision), or counted values by ridge |
| read parameters (value tables, head tables, context maps) | `qlm-block/src/fit/reads.rs:144-170` (scatter), `:192`; `fit/plan.rs:281` | V, V2, U/Ux | the frozen readout | no | B-linear | g3H2xLR base: dV, V2, Ux (GEN-003 H2xL), so every reference from dv3-ro100k-engine to cr1-em | as above |
| previous-sentence table VP | research only (`arch:v6/bnd001.py:110-112`); engine kernel `fit/story_read.rs:282-285` | VP | the frozen readout | no (uniform weights) | B-linear | dv3 and every reference after it | as above |
| story read, alone | `qlm-block/src/fit/story_read.rs:189-338` (softmax credit `:286`, Q `:294-301`, K `:326-337`, M `:302-314`, credit through M `:267`) | Q, K, U, β, M (VP optional) | the frozen readout | **yes**, and through its own value maps M | B | bnd002-PQC (the start of dv3) | EM over the latent (distance, word) address |
| **story read, fitted with INT downstream** | `arch:v6/bnd005.py:108-118` (numpy; INT input credit at `:114`) | Q, K, U, β, M | **INT's bilinear form and the readout** | yes | **C** | **dv3, hence dv3-ro100k-engine → kn5qa-w0.3 → kn5qa-ent → st-mix4em → ov-st-mix4em → nr3-em / nr6-em / nr7-em → cr1-em** | refit without INT downstream (B) now; EM later (A) |
| interaction block, own matrices | `qlm-block/src/fit/interact.rs:60-143` (`dz` at `:120`, P and R at `:132-141`) | P, R, O jointly | the frozen readout, then inside the block O → z → P, R | no | B (with a jointly fitted three-matrix product) | blk001-INT, in dv3 and every reference after it | selected named conjunctions fitted by the convex readout (A) |
| interaction block, upstream option | `qlm-block/src/fit/interact.rs:125-131` (`state`); consumed by the caller | an upstream read | the block and the readout | – | **C** when used | dv3 (through a numpy copy, not this kernel) | remove from fitting; keep for parity tests only |
| INT and the read jointly (`--groups ...,INT`) | `arch:v6/bnd005.py:116-117` | read and INT together | each other and the readout | yes | C | none adopted | do not use |

The public checkpoints **bc** and **fr** contain only class-A and class-B learning: the readout (A), the HMM role
blocks with a fixed SVD projection (A; `arch:v6/ctx10k.py:8-12`), and the attention step (B). Neither contains INT
or a story read. **Every reference candidate from dv3-ro100k-engine onwards, including nr7-em and cr1-em, contains one
class-C fit: the dv3 story read.** The later layers of that chain (KN5 n-grams, EM read weights, the operation and
collection reads) are counting, EM and convex log-linear fits (A).

## The procedures

### Readout (A)

- `linear.rs:199` `nll_grad`, `:230` `nll_grad_l2`, `:275` `grouped_nll_grad_l2` and `:363` `grouped_tied_nll_grad`
  are the gradients of the readout's own penalised log-likelihood with respect to W. The tied form also returns
  d/dβ of its own penalty.
- `linear.rs:447` `nll_grad_input` (`Mode::Input` at `:140`) is the **only kernel that exports credit**: dL/dX on a
  column range with W fixed. Every class-B fit below starts from it.
- The optimiser is SciPy's L-BFGS in the research layer (`arch:v6/pread.py`, `fit_grouped_native`).

### Signed decoder (A)

`decoder.rs:137` `position_stats` accumulates the gradient (`:181`) and Hessian (`:192`) of the log-linear objective in
θ; `:292` `fit_bucket` takes damped Newton steps. The features are evidence computed elsewhere (n-gram
log-probabilities, class models, reads), but no derivative is taken with respect to them.

### Attention step (B, own softmax)

- **Gradient.** `attention.rs:416-488`: a = g · v(k), ds = α(a − Σα a) (`:457`), dM = Σ ds EQ[q] EQ[k]ᵀ, dbb, dqb.
  `loss_grad` (`:516-522`) composes it with the readout's input credit (`:520`). The research twin is
  `arch:v6/lcurve.py:157-170`.
- **Credit.** It passes through the frozen readout (one component) and the step's own softmax. The fit alternates
  with the readout fit (COOP-ATTN-001).
- **Dependencies.** bc (ATTENTION-SCALE-001 BC-100k) and fr (COOP-ATTN-001 attention `coop100k-FR-p.npy`; see the
  checkpoint manifests). Every reference model reads through FR's attention.
- **Clean alternative: EM over the latent address.**
  - *Mathematics.* Today the model averages first and then decodes: x = [e(q); Σ_j α_j e(k_j)], P(y) = softmax(xW).
    EM needs the mixture form, which decodes first and then mixes: P(y) = Σ_j α_j P_W(y | e(q), e(k_j)), plus a
    null candidate.
    - E-step: the responsibilities γ_tj ∝ α_tj P_W(y_t | ·).
    - M-step for the addressing: maximise Σ γ_tj log α_tj(θ). The scores EQ[q]ᵀ M EQ[k] + bb + EQ[q]·qb are linear
      in θ, so this is a convex multinomial-logistic fit over the candidates (A).
    - M-step for the readout: a responsibility-weighted convex fit (A).
    - No derivative crosses a component. The read changes form: a mixture of decodes is what the engine's mixture
      reads already are (ARCH-038, the S2 read decoder).
  - *Cheaper first step.* The band-only arm B carries most of the gain. Its 68 parameters are per-query distance
    preferences, which is a mixture-weight estimate exactly like ARCH-038's.
  - *Evidence and expected cost.*
    - `arch:docs/results/attention-scale-001.md`, 100k: BC − U is −0.160 [−0.172, −0.147] and B − U is −0.128, so
      bands carry 80% of the gain. BC − B is −0.032.
    - Counted pairwise relevance did not beat positional controls in the counting stack:
      `qlm-v:docs/results-qlm-block-001-s2joint.md`, identity 3.9555 against dist4 3.9514 and randmass 3.9521. The
      S2 code is `qlm-v:v5/s2.py`.
    - EM over a mixture weight worked at this scale: `arch:docs/results/arch-2026-12-07-state.md` §8 (ARCH-038,
      −0.0098 bits, generation-safe).
    - Compute: with E W_R precomputed per word type, an E-step costs about n × pairs-per-position × V additions.
      That is roughly 1.4M pairs × 8.5k on the 15k-sentence frame, which is minutes.
    - Expected loss: between 0 and the content share (about 0.03 bits) if bands transfer to EM. The mean-to-mixture
      change of read form is the unknown.
  - *Qualification.* Use the ATTENTION-SCALE-001 frame: F1-100k, attention and readout fitted on 15k sentences,
    choices on dev 0-999, reported on select.
    - Arms: U (4.8069), B (4.6790) and BC (4.6474), frozen; B-EM; BC-EM; and BC-EM-plugin (EM's α used in today's
      mean read, readout refit), which separates the addressing from the read form.
    - Decision: BC-EM is within 0.03 bits of BC on select (the BC − B gap).

### Value tables, read parameters and VP (B-linear)

- **Gradient.**
  - `values/objective.rs:28-42`: g_t = W_R(p − y), scattered to rows by A_tj. The rows are solved exactly by Newton
    (`values/row.rs:81-97`, the Hessian W_R diag(p) W_Rᵀ − …) or by joint L-BFGS.
  - `reads.rs:144-170` scatters the read credit to value tables (a_j g_t) and context maps ((Σ a_j s(j)) ⊗ g_t).
  - `plan.rs:281` is the same with the routes precompiled.
- **Credit.** It passes through the frozen readout only, and routes and addressing are fixed. With
  `values/mod.rs:4-12` (for the memory-free F1 arm) the objective is jointly convex in V, with a unique minimiser for
  λ > 0. The same holds for U (the first-pass states are fixed) and for VP under uniform weights.
- **Dependencies.**
  - GEN-003 H2xL (dV, V2, Ux; `arch:v6/gen003.py:78`) is the g3H2xLR checkpoint under every reference from
    dv3-ro100k-engine onwards. BND-001's VP (`arch:runs/explore/bnd001-PREV@H2xLR.npy`) is in the same set.
  - Not in bc or fr.
- **Clean alternatives.**
  1. *Reclassify as A (a decision for the owner, not made here).* The fit is a penalised log-linear model whose
     logits are affine in its own parameters. W_R is a fixed design matrix, like any fixed feature. Nothing changes
     numerically. The qualification is the existing exactness tests: row Newton equals the joint L-BFGS reference
     (`crates/qlm-block/tests/values.rs:164,266`).
  2. *Counted values.* v_k = (W_R W_Rᵀ + λI)⁻¹ W_R ℓ_kᵀ, where ℓ_k is the counted log-lift of the next word when k
     is read.
     - It is closed form, with one d × d factorisation shared by every row. It still reads W_R, but takes no
       derivative.
     - Note that this is a squared-loss surrogate. Per-row ridge is not the same objective, since the exact
       objective is logistic and `row_newton` already solves it exactly per row.
  3. *No readout weights at all.* Read the lift table directly as a decoder feature, as the S2 read decoder does.
- **Evidence.**
  - `arch:docs/results/qlm-gen-003.md:40-53`: C (learned table) −0.046 select; H2xL −0.190.
  - The GEN-003 oracle aligned value (W_R's column for y) took copy events from 7.13 to 1.75 bits
    (`arch:v6/gen003.py` header). Aligned values are expressible in that space, which supports option 2.
- **Qualification.** Use the GEN-003 frame (FR, 30k sentences, dev 0-999). Arms: C (dev 4.4022) and C-ridge
  (counted). Decision: C-ridge is within 0.02 bits of C.

### Story read (B, own softmax and own value maps)

- **Gradient.** `story_read.rs:244-338`.
  - The credit is first taken back through each distance's value map: h_d = g(I + M_d)ᵀ
    (`:267`, `story/read.rs:191`).
  - Then come the softmax credit ds = b(a − ā) (`:286`), dQ (`:294-301`), dK (`:326-337`), dM, dU and dβ
    (`:302-324`).
  - The research twin is `arch:v6/hist.py:122-150`.
- **Credit.** Within the component, it passes through its own value maps (VP·(I+M_d), a product of its own
  parameters) and its own softmax. Outside the component, it passes through whatever the caller's g came through.
  Alone, that is the readout (B). `story_read.rs:17-19` documents the INT state credit as an accepted input (C).
- **Dependencies.**
  - bnd002-PQC (Q, K through the readout only: B) is dv3's starting point.
  - dv3 itself was refitted through INT (see below).
- **Clean alternative: EM over the latent (distance, word) address.**
  - The E-step is the posterior over which earlier word, at which distance, explains y_t.
  - The M-step for the addressing is a convex log-linear fit in features of (s1(t), e(w_j), d_j). Q Kᵀ is replaced by
    one full bilinear matrix (din × d = 8k entries) so that the M-step is convex.
  - The values are per-distance counted lift tables (the S2 read decoder form), or VP and M_d by alternating convex
    fits (B-linear, see above).
  - Evidence: `arch:docs/results/qlm-bnd-005.md:53-56`, where dv3 is −0.064 against the fitted three-sentence
    addressing; BND-001's uniform PREV read is −0.059 (`arch:v6/bnd002.py` header). So the uniform read already holds
    most of the continuity gain, and the addressing adds the rest.
  - Qualification: the BND-005 frame, with arms as in the plan below.

### Interaction block (B, with a class-C option that a reference used)

- **The form.** `qlm-block/src/interact.rs:1-19`: o = ((sP) ⊙ (sR)) O, added to the [e(cur) | r] columns. Reference
  `arch:v6/block2.py:75-115`.
- **Its own fit.** `fit/interact.rs:109-143`.
  - The readout credit g on the output columns gives dO = Σ z ⊗ g, dz = g Oᵀ (`:118-121`), dP = s ⊗ (dz ⊙ a2) and
    dR = s ⊗ (dz ⊙ a1) (`:132-141`).
  - The credit passes through one frozen component (the readout). Inside the block it passes through O into P and
    R: three learned matrices in sequence, fitted jointly. That is a non-convex trilinear fit.
  - §3 lists "learned projection stacks fitted jointly" as not allowed. A rank-m factorised bilinear form with no
    activation sits at that edge. The stocktake flagged it as "needs review"; this audit keeps it at B, flagged.
- **When it crosses two components.**
  - `fit/interact.rs:125-131` always computes `state`, the credit of the block's *input*
    (((dz⊙a2)Pᵀ + (dz⊙a1)Rᵀ)/sd). The engine never composes it with anything.
  - It becomes class C when a caller adds `state` to the readout's direct credit on the same columns and passes the
    sum to an upstream read's credit kernel: `StoryRead::grads` (`story_read.rs:189`), `ReadPlan::grads`
    (`plan.rs:281`), `Model::read_grads` (`reads.rs:192`) or `AttnStep::grad` (`attention.rs:416`). That is the use
    documented at `fit/interact.rs:14-16` and `fit/mod.rs:9-10`. The upstream read's credit then crosses the block
    and the readout.
  - Fitting the block and an upstream read in one optimiser is also C (`bnd005 --groups ...,INT`).
  - The engine kernel is exposed to Python as `Interaction.grads()["state"]` (`qlm-python/src/interact.rs:75-77`). In
    the research repository its only consumer is the parity tool `arch:tools/story_read_parity.py:89`, which checks
    P, R and O and does not use `state` for fitting.
- **Was a reference fitted that way? Yes.**
  - `arch:v6/bnd005.py:108-118` re-implements the same input credit in numpy (`gX = g + ... / SD`, `:114`) and passes
    `gX[:, D:2D]` to the story read's backward pass (`:115`).
  - `arch:docs/tables/explore/bnd005-dv3.json`: groups Q, K, U, β, M; `"int": true`; trained on slice
    30000:60000; dev 3.9496.
  - dv3-ro100k (`bnd005-dv3-ro100k.json`) only refits the readout: its M norms are identical to dv3's.
    `dv3-ro100k-engine.json` loads that state, and it is the root of the cr1-em chain
    (the reference manifest, R1).
  - The joint option (INT among the groups) was used only for dv3-int (groups `["INT"]` alone, so B). It was not
    adopted (`coherence-candidate-bnd005.json`, `not_adopted`).
  - blk001-INT itself (`arch:v6/blk001.py:69-75`) is the block's own fit through the readout: B.
- **Replacement: explicit named-quantity conjunctions, fitted by the convex readout (A).**
  - *Mathematics.*
    - O is absorbed: z O W_cols = z (O W_cols). Appending z to the readout's inputs and refitting the readout makes
      O redundant.
    - P and R become selection matrices, so z_k = s_{a_k} · s_{b_k}: a product of two named, standardised state
      columns from the blocks [e(cur) | r | H1 | K4]. Each product can be named, inspected and attributed.
    - Candidate pairs (192·193/2 ≈ 18.6k) are ranked by the readout's own score statistic, the norm of
      Σ_t f_t (p_t − e_{y_t}): the gradient of the readout's convex objective with respect to a new column's
      zero weights, which is A. Pairs can also be ranked by counted lift of the conjunction.
    - The top m are kept, and the readout is refit (convex, A). Nothing is fitted through anything.
  - *Evidence and expected cost.*
    - INT m = 32 is −0.080 (16,384 parameters) and m = 128 is −0.083 (`arch:docs/results/qlm-coherence-002.md:97-98`).
    - A fixed, unselected conjunction family fitted only by the readout gained little: e ⊙ r (T1) is −0.002
      [−0.013, +0.010] overall, but −0.077 on retrieval-eligible tokens
      (`arch:docs/results/ctx-2026-12-01.md:40,68-69`; `arch:docs/tables/explore/ctx10k-transform.json`).
    - Selection is therefore the open question. The expected recovery lies between 0 and 0.08 bits.
    - Cost: one score pass plus one readout refit, about 1 h on 30k sentences (as blk001's own fit, 2,114 s).
  - *Qualification* (blk001 frame: H2xL+R+PQC, train 0-29,999, dev 0-999):
    - Arms:
      - base: 4.1289;
      - INT: 4.0489;
      - ABS: INT's P and R frozen, O absorbed into a readout refit (convex). This shows whether the joint O matters.
      - SEL-32 and SEL-128: selected conjunctions with a readout refit;
      - RAND-32: random pairs (a control).
    - Decision: SEL is within 0.02 bits of INT, and coherence-002's character first breaks are no worse (INT took
      them from 39 to 64).

## Plan

| step | change | class after | blocks | qualification |
|---|---|---|---|---|
| 1 | Label the upstream option: `InteractionGrads::state` is kept for parity tests only, and no fit consumes it. A documentation change in `fit/interact.rs` and `fit/mod.rs`, when code changes are agreed | – | nothing | none |
| 2 | Refit the dv3 read **without INT downstream** (`bnd005.py fit NAME --no-int --groups Q,K,U,beta,M --slice 30000:60000`, as dv3), then INT at those states (blk001), then the readout | B (no C left in the reference chain) | step 1 | dev 0-999 against dv3 3.9496 and dv3-ro100k 3.7253, and BND-005 blind reading. Non-inferior within 0.02 bits, then rerun the cr1-em bench on the new root |
| 3 | INT → selected conjunctions in the readout | A | step 2 | as above (blk001 frame) |
| 4 | Attention → EM over the address (B-EM first) | A | none | ATTENTION-SCALE-001 frame, as above |
| 5 | Story read → EM over (distance, word) | A | steps 2, 4 | BND-005 frame: dv3, dv3-noint (step 2), EM-dist (counted per-distance values), EM-dist-VP (frozen VP, convex M); within 0.02 bits of dv3, reading no worse |
| 6 | Value tables, reads, VP: decide on reclassifying B-linear as A; otherwise use counted values | A | decision | GEN-003 frame, as above |

## Status (2026-12-08, evening)

| step | state | evidence |
|---|---|---|
| 2 | **done**: dv3c (the read refit with `--no-int`, so no INT credit) is the reference; dv3 is kept as lineage | dv3c-ro100k@177 against dv3-ro100k@148 on select (dev 1000-2999, 123 stories, story-paired bootstrap): the clean lineage costs **+0.0163 bits [0.0112, 0.0214]**. Non-inferiority at 0.02 is not established; dv3c is kept for compliance, and the cost is recorded |
| INT removal | **tested, rejected for now**: dv3c-noint-ro100k (INT zeroed, readout refit, class A) | noint@304 against dv3c@177 on select: **+0.0795 bits [0.0719, 0.0869]**, worse despite 127 more iterations. INT stays in the reference, labelled an **excluded form** (a learned bilinear GLU-style FFN, class B by credit) pending replacement. The structural, retrieval, generation and capability checks were not run: they guard a removal, and there is none |
| 3 | **next**: replace INT by selected named conjunctions refitted by the convex readout (A) | the route above; INT's 0.08 bits is the target to recover |

Where backpropagation-style credit remains (all class B; there is no class C in the reference chain):
- **Attention step:** credit through its own softmax and the frozen readout (step 4: EM over the address).
- **Story read:** credit through its own softmax and value maps and the frozen readout (step 5: EM over distance and word).
- **Interaction block (INT):** P, R, O fitted jointly through the frozen readout. The form is excluded (step 3).
- **Value tables, reads, VP:** B-linear, convex at a fixed design (step 6: decide on reclassification).

So QLM's reference is free of cross-component (class C) credit. It is **not** strictly backpropagation-free: four
mechanisms still pass the chain rule through one frozen stage.

Until step 2 is done, the claim in §3 must stand as written: QLM is not yet free of cross-component credit. Its
current references also contain one class-C fit (the dv3 story read).

## Research-only mechanisms (not in any reference; listed so that nobody promotes them)

- block2's ATT arm, with contextual Q, K and V learned through the readout (`arch:v6/block2.py:80-86`): B. It is a
  learned projection set fitted jointly, so do not port it.
- BND-005's state transitions T and the ARCH-K groups KC and VC (`arch:v6/hist.py`): B, and C when INT is downstream.
- BND-006's contextual keys (Qc, C): C, by the same frame as BND-005.
