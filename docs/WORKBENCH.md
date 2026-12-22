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
2. Send a message. Each message is sent with the earlier turns as one
   text, and the reply runs to the first END.
3. Open **Inspect** from the response. Its probability describes the
   prediction just before generation. The graph snapshot shows the state
   after the reply was written.
4. For the reads of every token, replay checks and link removal, open
   **Models** and load the checkpoint token by token. **Remove link**
   records the original prediction, removes one link and shows the new
   one. For a reproducible intervention with an explicit undo and replay
   check, use the [engine protocol](architecture/occurrence-acquisition.md#evaluation-boundary).

## Retain evidence

* A saved chat records the checkpoint of its replies. Replaying it while
  another checkpoint is served is a new run, and a note names both.
* Local history includes prompts, drafts and replies in plain text. Use
  **Temporary Chat** for an in-memory session. **Export Chat** saves a
  `.qlmwork` experiment for a regular chat. Replaying regenerates evidence
  from inputs. An export is separate from the model checkpoint.
