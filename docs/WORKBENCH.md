# QLM Workbench

[README](../README.md) · [CLI walkthrough](CLI.md) · [Roadmap](../ROADMAP.md)

Workbench is a macOS chat app for QLM models, released as `workbench-v*` on
[GitHub](https://github.com/chrishayuk/qlm/releases). This guide covers version 0.1.0.

## Install

On a Mac with Apple silicon and macOS 14 or later:

```sh
curl -fsSL https://github.com/chrishayuk/qlm/releases/download/workbench-v0.1.0/install.sh | bash
```

The script is the one published with the release. It checks the app against
the release's SHA-256 and its signature before installing it in
`~/Applications`. The app is ad-hoc signed, not notarised. A zip downloaded in a
web browser needs Control-click → **Open** the first time. The
[app's README](../apps/workbench/README.md#install) lists the install settings
and how a release is published.

Only a small built-in test model ships with the app. To chat with a real
model, choose a checkpoint folder under **Models** and press **Serve**, or
connect under **Settings → Engine** to a `qlm serve` you run on this Mac. An
engine on another Mac needs an SSH tunnel.

## Evidence limits

Use the app for exploration. **Workbench scores are excluded from
qualification pending engine parity.** Chat shows the engine's row as given:
Rust chooses every word. Each message is sent with the earlier turns joined
as one text (DB-40). Over HTTP the engine reports no per-token sessions yet,
so the reads of later tokens and link removal are on the token-by-token
**Models** page. Record the checkpoint and engine identities shown in the app.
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
