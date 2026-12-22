QLM Workbench for macOS: an app for chatting with QLM checkpoints. **No language model is published with it**: it ships with a small built-in test model only, so you need a checkpoint you fit yourself to chat with a model of your own. Every reply comes from the bundled QLM engine, or from one you start yourself on this Mac, through its local HTTP API.

## What changed

- Open **Explore tokens** beneath a live Chat reply to inspect probabilities, graph reads and link removals. The first prediction comes from the reply. Later predictions are labelled prefix replays and may have different graph state.
- Choose a checkpoint on the unified **Models** page. Chat distinguishes a model choosing END from an application error.
- Recovery after a crash checks the executable and process start time before signalling an engine. Old PID-only records are ignored.

## Install

On a Mac with Apple silicon and macOS 14 or later:

```sh
curl -fsSL https://github.com/chrishayuk/qlm/releases/download/workbench-vVERSION/install.sh | bash
```

The script is the `install.sh` attached to this release, and it installs this release. It downloads the zip below and, before unpacking it, checks that it is intact and is this release's: it compares it with the SHA-256 published in this release and verifies the app's ad-hoc signature. These checks do not show who made it. It then installs the app in `~/Applications`. To read the script before running it, download `install.sh` from this release, check it against `install.sh.sha256`, and run it with `bash install.sh`. To install by hand, download the zip, check it with `shasum -a 256 -c` against its `.sha256` file, and unzip it.

## Signing

The app is **ad-hoc signed, not notarised by Apple**. Installed with the command above, it opens normally. If you download the zip with a web browser instead, macOS says that it cannot check the app for malicious software and will not open it. To open it anyway, Control-click the app, choose **Open**, and confirm. Or allow it under **System Settings → Privacy & Security**.

## Models

Only a **small built-in test model** ships with the app. It is a 32 KB fixture used by the app's checks, not a language model. To chat with a model of your own, do either of the following:

- Choose a checkpoint folder of your own under **Models** and press **Serve in Chat**.
- Under **Settings → Engine**, connect to a QLM engine you are already running on this Mac with `qlm serve`. An engine on another machine can be reached through an SSH tunnel.

No other model is published with this release.

## Who publishes

Only the repository owner pushes `workbench-v*` tags. No agent session pushes a release tag. The release workflow publishes only a tag of the form `workbench-vX.Y.Z` whose commit is on `main`.

## Assets

- `QLM-Workbench-VERSION-macos-arm64.zip`, the app, with the engine binary inside it.
- `install.sh`, the install script, set to install this release.
- A `.sha256` file for each.
