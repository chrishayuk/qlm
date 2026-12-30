# Can a graph learn what to compute?

**QLM universal graph research · 27 December 2026 · Isolated Rust experiments**

## Executive summary

**Yes, within a supplied language of possible computations. A general learning algorithm remains unproven.** From terminal answers, the learner recovered which anonymous symbols should change a reference, which occurrences to compare, where to write and in which direction to read. The acquired rules ran as graph computations. The researcher still chose the representation, register, primitive operations, grammar, search procedure and access to feedback.

1. **Correct answers hid incorrect computation.** On flat strings with permanently paired symbols, all 64 fits answered every paired test correctly. Only nine identified the complete rule. Randomising companions in 16 of 32 demonstrations, without changing one answer, raised this to 64 of 64.
2. **Retain competing explanations and ask where they disagree.** In a fresh 96-population study, three selected masking questions recovered the exact rule 94 times. Random questions recovered it 21 times. Both failures had already lost the truth to a shorter description. In another study, collapsing apparently equivalent explanations left 87 of 96 fits with no survivor after further feedback.
3. **Separate programs can compose.** Combining eight independently acquired dictionaries reproduced every reference in 384 new interleaved episodes under a supplied common order. Previously perfect sources with a conflicting reading direction kept only 45.5% of their old-task accuracy. The experiment supplied the merge and scope convention.
4. **Test the surviving explanation too.** Retaining old predicted effects helped expose 95 of 96 hidden exceptions in six questions, versus zero if only current disagreement guided selection. The advantage weakened sharply for exceptions conditional on time. Detection meant that no candidate survived. The learner could not invent a missing explanation.
5. **Incremental execution saved work on local edits.** Incremental graph probes used 84% fewer operations in a matched audit. Grouping 4,096 alternative programs by their behaviour on each input was about 25 times faster than the fully batched control on a small timing panel. At eight alternatives, batching won. On one repair problem a clean refit was faster and more accurate than guided edits.

**The most promising engineering result came from a later stress test.** A shared graph preserved 4,096 distinct histories in 25 states across twelve steps. The maximum at any step was two. When every choice was needed again much later, a single step needed all 4,096 states in this representation. The lifetime of an unresolved choice mattered more than the number of possible histories. This was an execution rule I supplied. It remains to be learned.

The clearest next experiment is to let a contradiction reopen the search over previously excluded explanations, then measure recovery, interference and work on unseen contexts. Keep this as research. The runs supply no basis for model promotion, natural-language understanding or a universal mechanism that discovers its own representation.

[Reproduction guide](REPRODUCE.md) · [Design and prior work](DESIGN.md) · [Evidence checks](REPLICATION.md) · [Resources](tables/resources.csv)
