## 10. Cost, verification and reproducibility

### What the work cost

The seven main campaigns had 64 groups of specifications. Counts below include repeated seeds, ablations, nested sample sizes and multiple evaluations of the same fit. Each row of scored output summarises a batch or condition. It is **not** an independent sample. In confirm, a model line usually represents one variant. A line in another campaign may contain many variants.

| Campaign | Specifications | Model records | Score records | Training wall s | Scoring wall s | Replay wall s | Max process MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Walks, repair and reuse | 1,280 | 11,872 | 30,192 | 1,710 | 676 | 784 | 33.8 |
| Command induction | 576 | 576 | 30,432 | 422 | 422 | 416 | 225.6 |
| Active walks | 352 | 352 | 16,896 | 1,361 | 77 | 69 | 34.9 |
| Anonymous events and clauses | 512 | 512 | 6,592 | 2,266 | 695 | 797 | 55.9 |
| Joint alternatives | 256 | 256 | 31,008 | 274 | 330 | 408 | 236.4 |
| Flat streams | 368 | 368 | 5,568 | 69 | 50 | 46 | 18.5 |
| Mask questions | 96 | 96 | 21,504 | 34 | 31 | 25 | 17.8 |
| **Sum or maximum** | **3,440** | **14,032** | **142,192** | **6,136** | **2,281** | **2,545** | **236.4** |

Summed user CPU seconds were 2,577, 1,283 and 1,342 for the same three stages. Wall measurements are per Rust process including startup, simulation and output. Training can include in-sample checks, source fits and active queries. Derived timing fields in the experiment sections count narrower operations. This table excludes pilots, compilation, orchestration, transport to the earlier dependency, reverse-order checks and supplemental audits. In particular the memory figure is a per-process maximum for the seven studies, not a machine-wide peak. See [resource table](tables/resources.csv) and the individual process receipts.

The largest obstacles are combinatorial. For P positions, a pair table can visit P² states per example pair. A dictionary with A actions and V types can represent A to the power V assignments, before chronology. A batch of complete transition maps stores a result per possible input occurrence for each retained operation. These costs do not vanish because an answer needs only one reference. The three most useful savings worked under different assumptions. Inverse reachability prunes infeasible paths when transitions are explicit. Partitioning alternative maps saves repeated executions when most operators agree in context. Incremental probing saves rebuilding unchanged dependencies after a local edit. None makes the remaining search generally tractable.

### Checks and remaining dependencies

* Each of the 142,192 main score records matched an evaluation from the same ticket in a fresh process after excluding timing fields. Repeated scoring does not retest the fit.
* Rebuilding the frozen source for each study against Knotrail 0.7.3 (ac37f0aa8511b4bf7d5967a2915cb42c0cbd51af) and refitting the first four specifications per group gave exact non-clock agreement on 256 specifications, 852 models, 672 extra fit records and 11,372 score records. Work counts and provenance fields were retained. The full original evidence and the subset check are logged in [check-core.log](runs/check-core.log).
* Refitting the 3,440 specifications in **reverse population order** reproduced all 14,032 model records and 11,872 additional search or repair records. Rescoring those models reproduced all 142,192 score records by seed. This checks unintended state across independent fits. The order of ablations inside each fit was unchanged. See [fit verification](runs/refit-verification.log) and [reverse scoring](runs/reverse-scoring.log).
* A second build in clean temporary folders reconstructed each original runner using only the archived source, published vendor export and cached registry packages. It repeated the 256-specification subset on 0.7.7. The three later sharing and intervention tests also rebuilt on 0.7.3. All 396, 564 and 48 respective supplemental records agreed outside clocks. See [clean builds](runs/clean-build.log). A clean copy regenerated all 26 CSV files byte for byte, including the paired effects and work ceilings. [Verification log](runs/complete-readback.log).
* The combined release runner passed 11 unit tests on each of the two dependency versions. The tests include comparison against small exhaustive domains and all subsets of a three-axis binary product. The main build passed formatting and strict Clippy checks. The repeat audit, finite packing comparisons, double masks and dictionary composition are supplementary. They did not alter the acquired models.
* The same researcher authored generators and solvers. Their representations and algorithms differ, but they share conventions and some infrastructure. This is a reproducible computation on one computer. It cannot rule out a common simulator error or demonstrate independent rediscovery by another researcher. A second execution on a different host, independently specified oracle and blind replication population remain desirable.

### Sensitivity to machine load

The [repeated timing check](tables/clocks.csv) compared identical operations, with no additional statistical samples. At 4,096 alternatives, the ratio of batched time to partitioned time was 25.45 in the main run, 27.00 on replay, 25.25 for the reverse refit and 25.39 on the older dependency. At eight alternatives the range was 0.18–0.22. The crossover between 64 and 512 persisted. For operation edits the reverse run used the same 5,067 versus 31,428 graph operations, with a 15.0-fold time ratio. The warm path was faster on 157 of 158 fitted populations with a matched comparison, in both orders. Timing sums over these repeated observations do not measure an end-to-end learner speedup.

### How to reproduce

Start in the folder containing this report. The [reproduction guide](REPRODUCE.md) documents the layout, dependencies, release commands, all seven studies, smoke checks and table generation. Hashes preserve a check on accidental modification. All sources, local Knotrail exports, manifests, learned model data, pilots and score-only additions remain in the archive. No historical or production checkpoint is needed.

To repeat the first masking fit and its 224 score records directly with Rust, run the following in a working copy. This example assumes registry packages are already cached.

```sh
set -eu
out=$(mktemp -d)
perl -e 'alarm 1800;exec @ARGV' cargo build --release --locked --offline -j 1
head -n 1 runs/quest/edit-0.spec > "$out/one.spec"
perl -e 'alarm 300;exec @ARGV' target/release/ug quest < "$out/one.spec" > "$out/one.model"
perl -e 'alarm 300;exec @ARGV' target/release/ug challenge < "$out/one.model" > "$out/one.eval"
wc -l "$out/one.eval"
```

This produced the expected 224 records. The new model and all its scores agreed with the archive outside the timing fields. The commands below verify the full evidence and locate two of the reported comparisons.

```sh
perl -e 'alarm 1200;exec @ARGV' python3 verify_evidence.py original edition fit evaluate
perl -e 'alarm 120;exec @ARGV' python3 show.py confirm 'right exact_trace' p=test g=dense-08-12
perl -e 'alarm 120;exec @ARGV' python3 show.py command 'hit refs' g=standard-induction p=novel m=infer
```
