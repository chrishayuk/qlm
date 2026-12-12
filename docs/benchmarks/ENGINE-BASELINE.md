# Engine baseline

The controlled measurements a later engine change is compared with. Add a section for each new baseline; do not edit an old one.

## 12 December 2026: main 9b21fdd

The tree that was measured (0eee0512) is identical to main's. It is compared with e955b97, whose engine code is the same as main's before the merge of #97 to #101 and #103.

**Method.** `scripts/qualify.sh` (perf and determinism): three rounds per build, alternated, medians; an Apple silicon Mac with no other
research jobs running; 1-minute load at most 5.1. A measure is flagged when it is more than 5% worse.

| measure | before | 9b21fdd | ratio |
|---|---:|---:|---:|
| story generation, tokens/s | 928 | 2,557 | 2.75 |
| composed generation, tokens/s | 906 | 2,275 | 2.51 |
| scoring, tokens/s | 38,813 | 38,790 | 1.00 |
| load, s | 0.27 | 0.27 | 1.00 |
| composed load, s | 0.81 | 0.81 | 1.01 |
| peak memory, MiB | 937 | 945 | 1.01 |
| 47 criterion benchmarks, time (geometric mean) | – | – | 0.73 (worst 1.02) |

- **Determinism.** Generation and scoring give the same output within a process, across three processes, and on both builds.
- **Why generation is faster.** One state times the readout no longer copies the weight matrix first (#99). The sums are bit-identical to the
  matrix library's on aarch64. On other processors the library is still used, so there is no speed-up there.
- **Feature extraction (#97).** On the same 8 stories, one thread, on a busy machine: 38 rows/s with the old research method, 12,400 with
  `story_features` (about 330 times faster; largest difference 8e-16). This is one operation. Extraction was about a third of earlier experiments' time, so
  removing it makes such an experiment about 1.6 times faster, not 330.

**Correctness of the same tree.** 39 of 39 checks of `scripts/qualify.sh --skip perf`; 810 Rust tests, 0 failed.
