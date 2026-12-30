# Independent-process deterministic checks

Three different tests are kept separate.

* Full evaluation replay reads a fixed acquired ticket and repeats every evaluation in a new process. validate.py checks identities, counts and all non-clock fields. This does not attest to the correctness of the implemented oracle or the search.
* Refit from the seed in a fresh invocation of the frozen program. Compare every model, ledger and prediction field except timing. Use the same population files. This is a determinism test, not independent evidence from additional data. Prefix sampling is by the original ordering only.
* Change one dependency. The QLM base uses Knotrail ac37f0aa8511b4bf7d5967a2915cb42c0cbd51af, version 0.7.3. Repository root of the experiment uses published 0.7.7. Build each campaign from its own frozen source, pinned to the former. Test the first four seeds of every spec. Compare non-clock fields, including evidence when present. Build directories are new, offline and cannot affect production. Latest combined runner also compiled and its unit tests passed against 0.7.3. Campaigns use different kernel version identities as new operations arrived. Do not substitute the latest binary for a historical campaign and assume provenance equality.

All clocks in JSON ledgers use fields us or ns, suffix _us, cold_ns, matched_warm or cold_single. Times are not stable under load. Extra unrolling in runs/unroll is a supplemental audit, no acquisition. See its README. Commands run from the experiment root.

```sh
perl -e 'alarm 2400;exec @ARGV' python3 reproduce.py runs/refit confirm 4
perl -e 'alarm 12000;exec @ARGV' /bin/zsh transport.sh confirm command ask stream joint flat quest
```

For a fresh rerun use a new output directory. Remove nothing from the evidence archive. transport.sh can use an already built executable if it exists. Change runs/x73 in a copy to set a new destination. Limit 0 for reproduce.py means all seeds. Both controls rely on the same source, simulator and computer, with no independent author.

The stronger matched-version control uses reverse_fit.py. It submits the same population specifications from last to first in a new process. It preserves the sequence of variants inside a population. It checks every model and ledger field described above by comparing canonical JSON digests within seed, also requiring the reversed ordering. The separate evaluate argument checks score rows from these fresh refits when run. Command for an empty location follows.

```sh
perl -e 'alarm 9600;exec @ARGV' python3 reverse_fit.py runs/new-reverse fit quest flat joint command confirm ask stream
perl -e 'alarm 7200;exec @ARGV' python3 reverse_fit.py runs/new-reverse evaluate quest flat joint command confirm ask stream
```

Additional timing analysis uses python3 clock_check.py after verifying saved records. The 0.7.3 repair panel is a subset of eight fits. The packing timing comparison uses the same first four fits and three parts per dictionary size from each available execution. Batching and grouping are timed in the same process. All repetitions use the same inputs.

The overnight rerun used reverse_score.py to schedule reverse_fit.py's evaluation pass in the order quest, flat, ask, command, joint, confirm, stream. It waits for the reverse training markers, estimates available time from per-process receipts and stops before beginning a group unlikely to fit. The deadline is an explicit ISO timestamp with timezone. The unwrapped reverse_fit.py command above reproduces the check without that scheduling policy.
