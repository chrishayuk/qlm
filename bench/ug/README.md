# Universal graph research archive

27 December 2026, UK · Rust research on a published QLM base and two published Knotrail versions

Open [the research report](REPORT.html) in a browser for the offline reading edition, or read [the Markdown report](REPORT.md). Both begin with the executive summary. The [reproduction guide](REPRODUCE.md) contains a small Rust-only example and commands for the full campaigns. No server or external model is required.

Use this folder as a record. Work in a copy when rebuilding or generating new measurements. The study binaries are local Darwin arm64 builds. For other platforms build the matching source. The complete evidence can be checked without running those binaries.

| Question | Where to look |
|---|---|
| What did the learner know? | [Design](DESIGN.md), [search and repair](CONFIRM.md), [questions](ASK.md), [commands](COMMAND.md), [events](STREAM.md), [joint assignment](JOINT.md), [flat input](FLAT.md), [masking](QUEST.md) |
| What was frozen? | runs/confirm, runs/ask, runs/command, runs/stream, runs/joint, runs/flat, runs/quest. Each has freeze.json, models.json and one specification file per group. |
| What did the model acquire? | .model files in each campaign. For walks, .fit includes the search and repair ledgers. Inspect the model in the context of its own source snapshot. |
| Are predictions reproducible? | [Independent process checks](REPLICATION.md), runs/check-core.log, runs/reverse-training.log, runs/reverse-scoring.log, runs/reverse and runs/x73 |
| What did the post-fit probes test? | [Loop references](runs/unroll/README.md), [double masks](COVERAGE.md), [context exceptions](CONTEXT.md), [equal values](EQUALITY.md), [mixed sources](COMPOSITION.md) |
| Can different histories share future computation? | [Full path stress](FRONTIER.md), [layered state](FOLD.md), [later edits](REVISIT.md), [remaining-seed replication](EXTENDED.md). See [path counts](tables/frontier.csv), [layer measurements](tables/fold.csv) and [probe outcomes](tables/revisit.csv). |
| How much did this cost? | [Main resource totals](tables/resources.csv), [repeated timings](tables/clocks.csv), [comparison ceilings](tables/work.csv), individual .receipt files |
| Where are the numerical results? | tables contains population summaries, paired contrasts and supplemental audits. runs contains raw score records, replays, diagnostic experiments and unsuccessful development work. |
| Is this production code? | No. The top-level src is a standalone experimental runner. The history of the experiment is in STATUS.md. Frozen variants are preserved alongside their measurements. Nothing here is a QLM checkpoint. |

To check every archived file against its delivery digest, run the following from this directory.

```sh
perl -e 'alarm 300;exec @ARGV' python3 verify_bundle.py
```

SHA256SUMS covers the folder at delivery, except the manifest itself. This detects accidental changes. It is not an external signature.
