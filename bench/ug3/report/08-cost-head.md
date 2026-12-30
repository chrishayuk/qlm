## 9. Cost, scaling and independent verification

### What was measured

The host was Apple silicon running Darwin 27.0.0, Rust 1.98.0 and Python 3.12.2. Each fit and assessment is a bounded, single-process Rust invocation. Some independent processes overlapped on a shared machine. The following numbers are measured process wall time, not a promise of throughput. Fit includes all baselines, interventions and acquisition controls in that study. Assessment includes constructing test graphs and any assessment-only controls. MiB is the greater peak resident set of the first two processes, measured with Darwin wait4. Fit files are JSON experiment records, including statistics, training trajectories, multiple arms and evidence. These file sizes are **not** compressed model sizes. The program-size and graph-node columns in the linked tables are more informative about the executable.

Across the first fit and assessment of all qualifications, the 21 jobs in each stage used 702.16 and 147.86 summed wall seconds respectively, 552.70 and 117.28 user CPU seconds, and wrote 45,448,719 and 38,988,969 bytes. Peak first-fit memory was 407.3 MiB in JOINT-002. Replaying the sealed models and repeating their original fits took another 155.03 and 640.38 summed wall seconds. Repeated study arms and source reacquisitions count in these totals. They exclude compilation, development, reporting and the additional clean rebuild. Job overlap means the sum is not elapsed research time.

