# QLM Workbench

[README](../README.md) · [CLI walkthrough](CLI.md) · [Roadmap](../ROADMAP.md)

Workbench is a local macOS engineering preview. This guide covers version 0.7,
build 14. Its app bundle, models and workers are distributed separately from
this repository. Building `qlm-cli` does not install or update Workbench.
Without the preview, use the [Rust example](CLI.md#acquire-a-small-model-and-reopen-it).

## Evidence limits

Use this preview for exploration. **Workbench scores are excluded from
qualification pending engine parity.** The [audit](https://github.com/chrishayuk/qlm/pull/218#issuecomment-7892466272)
found two untracked source copies with different link-edit conventions.
The native chat chooses a displayed answer from a distribution in Swift.
The benchmark adapter can combine case variants and omit boundary symbols.
The historical B2Y adapter has its own tokenizer and decoder.

The selector dispatches by model name. In this preview, `DEL4-base-3` uses
DEL3-B2Y weights on engine `ef9570a`. Record the actual identities. Treat
zero milliseconds and zero MB on native frames as unavailable measurements.
Use the [CLI](CLI.md) to record raw distributions and generated IDs separately.

## Inspect a prediction

1. Open **QLM Workbench** from Applications and start a new chat with ⌘N.
   Select a checkpoint in the composer. Open its information card after
   loading and record the model and engine identities. Different workers
   can use different engine revisions.
2. For a language checkpoint, choose **Observe** to add context without
   generating or **Continue** to generate from a prefix. **Question** uses
   the chat question format. These are different inputs to the model.
3. Open **Inspect** from the response. Scrub the timeline and select a
   token. Its probability describes the prediction just before generation.
   The graph snapshot shows the state after the token was written.
4. Open **Playground** for the larger graph. Follow directed links from a
   selected occurrence. **Attention** shows available read weights and
   **Decisions** shows execution evidence. A visible link alone does not
   show that it changed the prediction.

## Try the bounded relational model

In builds with **DEL4 · WRRU-004-D**, select it and enter a prefix to predict
one token. Try `Lily gave Tom the apple. Lily gave Sam the pear.` and
inspect the available links. If **Remove link** is available, record the
original prediction, remove one link and inspect the new prediction.
**Restore links** returns to the original view. The preview is temporary.
For a reproducible intervention with an explicit undo and replay check,
use the [engine protocol](architecture/occurrence-acquisition.md#evaluation-boundary).

The installed build examined for this guide includes checkpoint
`c8e013cc…`. It predates the revised checkpoint schema merged in #265.
Keep its bundled worker with that checkpoint. Rebuilding the CLI from main
does not upgrade that model. Check the identity before comparing results.

## Compare and retain evidence

* **Compare** replays turns on a second checkpoint. Keep prompt mode and
  generation budget fixed. Use **Replay on Another Model** for a separate
  conversation. Graph edits require the original checkpoint.
* **Benchmarks** runs the selected suite where supported. Record the
  population, metric, coverage and refusals. A paired preference and an
  unrestricted top prediction can have different scores on the same input.
  **Milestones** tracks historical comparisons. A listed target is not
  evidence of completed transfer.
* Local history includes prompts, drafts and replies in plain text. Use
  **Temporary Chat** for an in-memory session. **Export Chat** saves a
  `.qlmwork` experiment for a regular chat. Replaying regenerates evidence
  from inputs. An export is separate from the model checkpoint.
