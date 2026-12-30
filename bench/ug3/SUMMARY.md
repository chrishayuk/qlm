# Can a graph learn what to change?

**QLM Universal Graph Research · Run 3**  
27 December 2026 · 11:43:30–14:00 UK · Isolated Rust experiments on Knotrail 0.7.7

## Executive summary

**Build a small experimental learner behind QLM's shared graph contracts. Defer large training and production integration.** A bounded editor learned where to change its programs and which computation to write from terminal feedback. It could reuse earlier programs in one graph across mixed symbolic and controlled-language inputs. The researcher still supplied the representation, grammar of edits, search algorithm and learning schedule.

The strongest result concerns **how much new evidence was needed**. With 16 target examples, a learner using prior programs recovered **1,885 of 2,304** intended references. Starting empty with 96 examples recovered **1,360** on the same cases. The advantage held in 15 of 16 environments with one tie. The bank had cost 240 earlier demonstrations per environment. In a separate test, six revision passes with history beat twelve from empty in 23 of 24 environments.

The strongest warning came from a **single changed symbol**. After training on varied story boundaries the mixed graph retained all its predictions under seven extra nodes. Renaming the question mark at the same root dropped correct references from **1,602 to 245 of 1,728**. In another experiment, compactly retaining over 282 billion fitting histories per problem yielded only 12/288 correct references once previously equivalent channels diverged.

The evidence supports transferable program induction and cheaper counterfactual execution within known operations. It does not establish an autonomous general learning algorithm. On ordinary prose, the recursive editor lost to unigram prediction on all three books. The most important next test is whether the learner can retain genuinely different explanations and use later, naturally occurring evidence to revise commitments without losing earlier behavior.

[Inspect three learned programs](examples/graphs.html) · [Reproduce the experiments](README.md)

**Evidence base** · 21 qualification studies, 25 development runs, 67 regenerated tables, 14 Rust tests, 1,521 fit records and 1,521 assessments independently reproduced with a clean executable. Counts describe this prototype. No existing model or production code was changed.
