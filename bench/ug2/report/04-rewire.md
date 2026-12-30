# 4. Revising a representation and paying for it

## REWIRE-001

A loop learned in development uses its argument twice. The same occurrence tells it where to start and which symbol to compare with. A serial chain cannot directly express “continue from here using the value found over there.” This experiment exposes the second dependency as a separate input. Splitting this wire is a researcher-supplied edit. The learner has to decide when to use it, where both inputs come from, which loop to apply and how to compose the output. It can point the second input at the result of another computation.

There are four tasks per seed. One needs a single lookup. Two require successively using different symbols from a query. In the most interesting condition the required last key is itself addressed relative to the first retrieval. Sequences contain no field or record delimiters. Six easy initial examples suppress rivals and permit an accidental shortcut. Add examples with competing matches and replay the earlier labels. The search enumerates trees of up to 12 constructors, retaining a cheapest expression per vector of training references and sharing repeated expressions in the deployed graph. The library is from development seed 9000. The generator, tested separately, supplies hidden layouts and can score addresses without exposing them to synthesis.

| Permission given to the learner | Correct longer-stream references after 12 updates, out of 6,144 |
|---|---:|
| Keep the first fit | 1,790 |
| Refit with the two uses still tied | 1,536 |
| Permit one split | 3,132 |
| Keys may only be simple movements from the query | 4,595 |
| Try tied, expand on failure | 6,131 |
| Immediately permit independent operands | 6,131 |

Revision rose from 4,701 at one update to 5,650 at three, 5,956 at six and 6,131 at twelve. It expanded in 144/192 final fits. All 192 fit the complete 18 examples. The derived-key condition reached 1,536/1,536 across 48 layouts. Movement-only keys scored zero there. Keeping the first fit scored 239. Every longer-stream miss was in one triple-query layout, seed 730024. Its training shortcut survived 18 examples. The earlier ten-constructor pilot also failed a layout where an eleven-constructor expression later fit. An apparent missing operation can be an inadequate search bound.

At 96 deployed split sites in the derived condition, deleting the newly supplied key removed all 1,536 targeted responses, with all 1,536 control responses unchanged. Cutting an input causes loss of a dependent result. A stronger test modifies the observation itself. Removing the final matched symbol gave the stipulated next match in 1,469 cases and absence in 67, all correct. The reference came from the graph while the acceptable effect of removal was set by the researcher.

The conditional expansion policy gave **no advantage** over immediate permission here. It tried 383,284 extensions versus 318,360 and spent 0.429 versus 0.384 seconds on search. Both arms received the same precomputed tables. The full comparison paid 310.66 seconds to materialise 12,862,877 ordered pairs. A production implementation would have to control that cost before claiming an efficient revision strategy. At query time the chosen graph needs only the selected operands.

[Design and constraints](../PORTS.md) · [Correctness, removals and sites](../tables/ports/scores.csv) · [Discovery work](../tables/ports/cost.csv)

## SQUARE-001

The expensive step prompted a separate engineering test. For a fixed comparison input, construct a one-step map that leaves a successful position unchanged and advances an unsuccessful one. Make absence absorbing too. Apply the entry movement once. Compose powers of the transition to cover exactly the remaining visit budget, then check whether the final position really passes. Induction on the number of transitions gives the first qualifying occurrence within budget, including at the last allowed visit. Each squaring doubles the number of transitions represented. The number of graph compositions grows logarithmically in the visit bound.

On all 192 earlier populations at 112 visits, the two schedules agreed at 26,562,206 unary and pair positions and on 4,608 fit decisions. Across these builds, 1,820,160 graph nodes became 59,904. Measured table construction fell from 170.05 to 7.95 seconds, **21.38×**. In a second process the comparison was 102.48 to 4.63 seconds, **22.14×**. All 192 comparisons favoured powers in both passes. These are within-run comparisons with varied order. The separate 310.66-second figure above includes different concurrent load. In a further randomized test over six programs per seed and nine horizons, all maps agreed. With only one visit, just 4/16 first-pass comparisons favoured powers, with a median ratio of 0.92×.

This is a supplied optimisation for pure deterministic transitions on an immutable input. It preserves the terminal map. Individual visit nodes, their costs and their edit surfaces disappear. Keep the original graph for causal tracing or replay at a particular visit. The number of within-row pairs is still quadratic. Avoid turning this disposable index into a second model representation.

[Proof scope and benchmarks](../SQUARE.md) · [Paired replays](../tables/power/times.csv) · [Random programs](../tables/square/times.csv)
