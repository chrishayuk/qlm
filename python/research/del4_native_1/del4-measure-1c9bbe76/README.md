# What changed with the DEL4 engine?

19 December 2026, development evidence. This tests migration of B2Y on
current main. There is no fitted DEL4-native-1 checkpoint in this comparison.

Compare frozen fcfcf2c / 08a5777f with 1c9bbe76 / 5fd7b229. All 127 array
entries match, with the same vocabulary. The migration declares a 16-version
slot limit. See sources.sha256 for binary, manifest and scorer hashes.
The shared CLI executes both systems. No model training or sealed data.

## Targeted control

Three name pairs, four pairs of distinct numbers and both owner orders give
24 contexts. Each has two individual questions and one combined question.
Greedy decoding, 12 tokens maximum, one sentence, exact trimmed first line.
All 72 outputs match across engines. Both scored 24/24 combined and 0/48
individual. Both returned the product on 28/48 individual questions.
That is an output observation. It does not identify the internal cause.
These are templated development probes, not independent population estimates.
Changing owner order also changes word order. A graph-only intervention with
fixed text remains necessary to attribute any improvement to directed edges.

## Generation and cost

Three fixed prompts from delivery's cli-compare.sh, seeds 1–3, temperature
0.8, top 20. Nine 200-token continuations per process. All 1,800 generated
IDs and all nine strings match in all three repetitions. This sample gives
no blind quality estimate or likelihood comparison.

| Measure | Original B2Y | Current engine with B2Y-mv16 |
|---|---:|---:|
| Median tokens/s | 132.1 | 147.8 |
| Range | 126.3–146.5 | 147.1–151.6 |
| Maximum RSS (MiB) | 803.6 | 769.5 |

One process per batch, elapsed includes model load and prompt processing.
Runs interleaved AB, BA, AB with other jobs on the machine, including QA.
Treat timing as indicative. Delivery's historical words/s excludes load
and uses a different unit. Do not combine the two.

Run python3 -B verify.py here to check saved generation and ownership data.
The original compare.py, owners.py and total.py recreate those measurements
in the working directory. Run them only in a new output directory on the
archive host with the recorded binaries. Bound each with a wall timeout.

## Registered development QA

Using delivery's day-2026-12-14/n7b/verify_qa.py on the current CLI and
b2y-mv16 with svamp,arith, compare greedy output against archived B2Y strings.
All 300 SVAMP and 2,000 arithmetic answers matched, including errors.
The arithmetic sample takes every tenth row. It scored 1,804/2,000 (90.20%).
SVAMP first-line scoring gives 47/300 (15.67%). The numeric rescore on
these same predictions gives 48/300 (16.00%) per delivery's archived audit.
The 90.27% arithmetic figure has no match in this sample. See qa.log.

The controlled D2 test in crates/qlm-block/tests/compose_numeric.rs
(a_later_read_computes_once_from_every_result_its_operand_may_be) shows how
a later read can preserve two explanations of 7 and consume it once.
The next benchmark should score unseen ownership swaps and transfers before
and after native fitting, then intervene on just the owner edge with text fixed.
Keep the total questions as controls. This development set is now spent.
