# Cost of observing a prepared prediction

These are local measurements on macOS arm64 with the earlier integration candidate (engine 1). The current engine 2 preserves these single-line semantics and corrects multi-line prompts. Treat these timings as historical measurements. See [all 54 runs and 15 paired summaries](observer-cost.json) for pins, exact Foundation source hashes, raw timings, output digests and the training population fingerprint. Each size uses an independent fit on a prefix of 10,000 NUL-separated TinyStories. Each demand returns the whole distribution and up to 32 ordered witnesses. Four literal prompts are repeated. This workload includes conversion to the Runtime result but excludes application rendering, transport and reading a saved trace.

At each level 256 matched pairs alternated order on one prepared handle after warm-up. The ratio column is median observed duration divided by the matching call with no capture parameter, computed per pair. All 3,840 pairs produced equal public results. The OFF median overhead was below 0.5% at all sizes. SUMMARY includes hashing complete requests and results. PROFILE adds an operation span and any available progress. More detailed levels retain bounded copies of evidence. These are experimental timings and can vary with contention.

The other columns are medians across three separately launched processes per size and level, randomized within round. Each process warms up eight times and times 128 calls. Percentiles are nearest rank in microseconds. Peak RSS is whole-process MiB. Count, serialized KiB and write milliseconds cover 128 envelopes including an end-of-batch file sync. The writer runs outside measured execution. NONE omits the capture field. Separate process throughput is noisy, so use the paired ratios for observer overhead.

| Stories | Level | Paired ratio | Requests/s | p50 µs | p95 µs | p99 µs | Peak MiB | Events | KiB | Write ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | NONE | 1 | 2458 | 419 | 476 | 556 | 7.8 | 0 | 0.0 | 0.00 |
| 100 | OFF | 1.0023 | 2600 | 378 | 464 | 516 | 7.8 | 0 | 0.0 | 0.00 |
| 100 | SUMMARY | 2.0104 | 1370 | 735 | 795 | 892 | 7.8 | 0 | 92.1 | 7.67 |
| 100 | PROFILE | 1.9937 | 1318 | 759 | 839 | 891 | 7.8 | 128 | 101.8 | 9.13 |
| 100 | TRACE | 3.1120 | 819 | 1208 | 1397 | 1429 | 8.5 | 3904 | 7262.4 | 41.80 |
| 100 | RESEARCH | 3.1811 | 818 | 1224 | 1386 | 1443 | 8.5 | 4032 | 7610.6 | 42.51 |
| 1000 | NONE | 1 | 2745 | 362 | 419 | 512 | 23.3 | 0 | 0.0 | 0.00 |
| 1000 | OFF | 1.0020 | 2478 | 390 | 476 | 501 | 24.6 | 0 | 0.0 | 0.00 |
| 1000 | SUMMARY | 1.9146 | 1394 | 718 | 780 | 831 | 23.6 | 0 | 92.3 | 9.07 |
| 1000 | PROFILE | 1.9061 | 1347 | 730 | 835 | 856 | 25.2 | 128 | 102.1 | 8.11 |
| 1000 | TRACE | 2.9806 | 895 | 1125 | 1206 | 1268 | 23.7 | 4480 | 7117.6 | 36.08 |
| 1000 | RESEARCH | 3.0576 | 968 | 1038 | 1154 | 1202 | 23.8 | 4608 | 7463.2 | 35.20 |
| 10000 | NONE | 1 | 1549 | 657 | 910 | 983 | 99.9 | 0 | 0.0 | 0.00 |
| 10000 | OFF | 1.0046 | 1299 | 771 | 1091 | 1243 | 99.6 | 0 | 0.0 | 0.00 |
| 10000 | SUMMARY | 1.6250 | 947 | 1066 | 1354 | 1557 | 100.0 | 0 | 92.6 | 11.06 |
| 10000 | PROFILE | 1.6109 | 1205 | 816 | 1073 | 1291 | 100.5 | 128 | 102.3 | 8.46 |
| 10000 | TRACE | 2.3155 | 756 | 1325 | 1608 | 1686 | 100.5 | 4480 | 7093.8 | 37.12 |
| 10000 | RESEARCH | 2.3507 | 867 | 1151 | 1374 | 1455 | 100.5 | 4608 | 7435.1 | 31.12 |

## Reproduce

Supply an absolute path in TRAIN to the matching ordered NUL-separated training corpus. Keep outputs private. Use a fresh directory for each campaign. The example driver accepts at most 4,096 timed calls. The process runner requires a Unix platform with wait4 and Perl.

```bash
cargo build --release --locked -p qlm-api --examples
folder=$(mktemp -d)
for n in 100 1000 10000
do
  target/release/examples/observe train "$TRAIN" "$folder/model$n.db" "$n"
  target/release/examples/paired "$folder/model$n.db"
done
python3 -B scripts/qualify/observe.py target/release/examples/observe "$folder" "$folder/results"
```

Original 3,047/s figures covered a different prepared study over 128 unique prompts. The table measures the current Runtime workflow. It cannot isolate UI latency or the cost of one acquired computation.
