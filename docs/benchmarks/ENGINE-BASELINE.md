# Engine baseline

The controlled measurements a later engine change is compared with. Add a section for each new baseline; do not edit an old one.

## 12 December 2026: main 9b21fdd

The tree that was measured (0eee0512) is identical to main's. It is compared with e955b97, whose engine code is the same as main's before the merge of #97 to #101 and #103.

**Method.** `scripts/qualify.sh` at revision `4e8b2ec7` or earlier (since replaced by `scripts/qualify/cost.py`) (perf and determinism): three rounds per build, alternated, medians; an Apple silicon Mac with no other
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

## 27 December 2026: engine/retire-formats-1-2, score workload

Engine revision 9f4240c2 (after the deletion of StoryAdmission and the story state's unread parts), measured on its
own: there is no paired comparison build in this section.

**Method.** `scripts/qualify/perf.py --ckpt del4-native-1 --score-stories N` (checkpoint d551bac5, format 3, its base
model; the script has no option to run the score workload alone, so load and `story_greedy` ran too), with the
package copied from this tree's `qlm-python` cdylib as `scripts/qualify/run.py` builds it. Three processes at
`N = 64` and three at `N = 1`, alternated, under `/usr/bin/time -l`. One Apple silicon Mac with 16 cores, **heavily
loaded**: the 1-minute load average was 22 to 25 throughout (other agents' builds and runs). The times are therefore
only indicative; the instruction counts are the measure to compare.

| measure | value |
|---|---:|
| score, tokens per run (64 copies of the fixed story) | 5,312 |
| score, bits per token | 3.417252 |
| score, tokens/s (best of two runs in a process; median of 3 processes, range 2,709 to 2,946) | 2,872 |
| instructions retired, `N = 64` minus `N = 1` (63 stories × 2 runs × 83 tokens; median of 3 pairs, range 17.99e9 to 18.51e9) | 18.46e9 |
| instructions per scored token (from that difference) | 1.77 million |

- **Determinism.** The score sha256 is f382364beec62e0bbe7708922764870f05943202e16f26c0183abfbcbe99a94d in every
  process at `N = 64` (3257eccab13a8dfedf59d65b4818777af1fc990ec8d5700fc2a884792d9bbdfb at `N = 1`), identical within
  each process.
- **Not comparable with the 12 December figures**, which scored another checkpoint (the research reference) on a quiet
  machine.
