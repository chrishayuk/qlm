> Historical assessment from the preview programme. See the [current Workbench guide](../../workbench.md) for supported commands.

# Trying QLM Workbench Research on this Mac

30 December 2026 · Experimental TS-001 · macOS 27, Apple silicon. The
development package has its own bundle ID and data directory. The installed
stable application is unchanged. Keep Samples beside the app for the
optional frozen sample. Use trusted local files only.

## First run

1. Open **QLM Workbench Research.app**. **Training → Train Foundation and
   save** acquires a model from the included 100 TinyStories. The staged
   receipt includes the 80- and 100-story checkpoints, approvals, costs,
   node and edge counts. **Continue with 20 stories** publishes a second
   selectable pin in the same local database. Quit and reopen.
2. In **Models**, use the 100-story revision in **Playground**. Choose
   **Predict next word** on `Once upon a time there was a little`. Choose
   **girl** and **Next page**. Read the ordered slot pairs, line and story,
   operation, qualification and permit references. Save the observation.
   Reopen it from **History** and verify cold replay. Try **Generate** with
   seed 42 or compare the open revisions on the same prompt.
3. In **Evaluation**, select the 100- and 120-story checkpoints and choose
   **Score held-out stories**. Leave the view on Joint and choose **Largest
   regression**. Inspect the individual story's reported costs. The other
   three views summarise diagnostic rows. **History → Open recording** can
   open the included TS-001.qlmpanel without training.
4. **Historical scores** shows the preserved reference records separately.
   The [parity review](workbench-parity.md) identifies runners, reports and
   registrations. Historical model files cannot be loaded here.

Application data lives under `~/Library/Application Support/QLM Workbench Research`.
Local training keeps the input and receipt. Recordings include prompts and
raw public results. Use **Show saved files** to find the records. Opening
a recording never opens a model from a path inside that recording. Models
opened externally must be selected again before verifying a replay.

## What ran

* Workbench base `aac28890`, Research 0.3.0-dev. The app invokes only the
  bundled CLI. It discovers through bounded info, preserves the explicit
  locator, checks the pin via model.info and requests rows via model.run.
  Foundation study `955658fe` was supplied through Runtime. Worker
  `c081722f…` was exercised interactively for train and append. The final
  worker `fa23cf3ada6659405a63ef5ddaa81b7284f48673517513b58282fe77a5b75305`
  repeated train, append, pinned reopen and scoring in the Swift package
  checks. The native UI rediscovered both pins and ran paired evaluation,
  saved results, opened the largest loss and reloaded the report offline.
* Train 76,231 bytes, SHA-256 `5fb2b963e8e66aa5b71c63e18ce1745c0e0565f00b5fe8a9a71aab0e4d593a35`.
  Append 17,338 bytes, `7003f1fb2ceefd7e2b2d5480c16a562786031fc7886880166aeeb2f5b0937bd2`.
  Held 85,584 bytes, `0cb99f376cd5da73841985085bf5295591ca94b7339840591a0c64094645016b`.
  Each invocation supplied 100,000 bytes and the corresponding document limit.
* Exact case and ASCII whitespace, original lines, training vocabulary
  frozen on [0,60), 1,593 outcomes, scoring-only UNK at 0, no END.
  The 100-story prediction ranked girl first at 0.20146329848258543.
  There were 87 votes overall and 35 matching witnesses for girl.
  Four per page. The UI verified offset 4 and full raw replay after reopening
  the recording. Row digest `2d15d4c14dbc4f967a5a8c8e01f74c4db896bf7924a2c9f0195f5f1fd3871fee`.
  Seed 42 with a three-token budget returned the prefix plus
  `tail. They played`, stop limit. Stale row and 33-witness requests
  were refused by the worker.
* The following table uses the Runtime summary for the joint view. There
  were 16,261 within-line target positions, including 2,825 UNK targets.
  Ties share credit. UNK earns zero rank credit. Bits include the UNK
  bucket. Do not compare these numbers to historical known-word perplexity.

| Training stories | Revision | Bits per target | Top 1 | Top 5 |
|---|---|---:|---:|---:|
| 100 | `cb9061b7ec1047b3de1cd7993cd2400383c26b88023d6890f65e735525d75cce` | 6.955742 | 17.10% | 33.13% |
| 120 | `56611685e7da4790afc011be4cfed81b2b4ff1228eb49c8f2f47e0aedc9d8a74` | 6.820917 | 16.92% | 33.56% |

96 stories improved in total bits and four regressed. Story 72 rose from
709.340 to 714.169 bits across 110 targets. This study establishes neither
a learning-efficiency trend nor a causal explanation. The experiment uses
the supplied population. Comparisons on custom models need independently
verified split separation and vocabulary identity. The current report
checks input hash, engine, schema, vocabulary size, coverage and denominators.

## Separate baseline notebook

The baseline release worker acquired 32 prepared training lines interactively
in 132,870 trials and 11.68 seconds. Revision
`0a60643fadf1b6ee0e83f983c2cb68ffd203de535afd6880a7a904431bd99ce6`
reopened. For `the little girl saw the`, the engine reported five
occurrences, four links, a query at 9 and a path from 1 to 3. Removing
that link took little from 25.297% to 0.396% and selected END. The inverse
restored the distribution exactly. Removing 5 → 7 left it unchanged.
The four rows replayed after quit and reopen. The two-prompt diagnostic
scored 1/2 and the miss opened its recorded graph. The release worker and
the development worker have different build identities. Exact replay
requires matching identities. The shipped worker also passed the synthetic
`A x B y A` control, inverse, sampled replay and wrong-pin tests.

## Build and scope

From the isolated checkout, set QLM_NATIVE_CLI to a private copy of the
verified experimental binary, FOUNDATION_MODELS to the folder with the
frozen model.db, FOUNDATION_CORPUS to the folder with train, next and held,
and optionally TINY_TRAIN to the prepared baseline lines. Run
`bash apps/workbench/build-research.sh`. It stages a new app, signs
locally, verifies the signature and tests the packaged worker using
Research/Checks.swift. Omitting the Foundation inputs builds the baseline
configuration. The experimental worker and datasets are external inputs.
This local build is ad-hoc signed and has no notarisation or distribution
approval. No Rust implementation changes are included.

See [architecture](workbench-architecture.md) and [API gaps](workbench-integration.md).
The current Foundation contract supplies bounded evidence and model-level
references. It lacks withdrawal, reversal and individual held-out prediction
traces. The notebook preserves a selected observation and notes. Longer
scientific protocols, historical runners and per-operation learning history
remain open.

The final archive tab displayed six saved records and ten B2 measurements.
The package check decoded the bundled receipt, checked trace counts and
confirmed 6/82 unrestricted versus 18/82 choice for DEL4-base-3. The
simplified row layout also passed the native accessibility read. A prior
iteration disconnected the Mac automation service on this tab. The last
build reopened the saved paired report and selected story 72.

The package includes a Swift-check evaluation report for offline inspection.
It has the same predictions and scores as the interactive run. Clocks and
filenames differ. The recorded UI timings were 13,382 and 15,182 ms for
the two evaluations. They are single observations with a debug worker.
