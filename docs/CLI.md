# QLM command line

[README](../README.md) · [Workbench](WORKBENCH.md) · [Roadmap](../ROADMAP.md)

These commands target [57839f59](https://github.com/chrishayuk/qlm/commit/57839f59d9045104b27add8ddcaf1708e6cb7a39).
Run them in a POSIX shell at the repository root with Rust and Cargo installed.
Use the checkout binary throughout. Older releases and the top-level help at
this revision omit some research commands.

## Acquire a small model and reopen it

Use a new output directory for each fit. Each line is a separate document.
The two repeating patterns below make a small, inspectable example.

```sh
cargo build --locked --release -p qlm-cli
qlm=./target/release/qlm
"$qlm" --version
d=$(mktemp -d)
for i in $(seq 1 12); do printf 'A x A x\nB y B y\n'; done > "$d/train"
"$qlm" acquire "$d/train" "$d/model" "$d/trials.jsonl" 2026-12-20T00:00:00Z \
  32 64 4096 10000 31 200 20 10000
printf '%s\n' '{"prompt":"A x B y A","max_tokens":0,"distribution":true}' \
  | "$qlm" run "$d/model" > "$d/predictions.jsonl"
cat "$d/predictions.jsonl"
```

The fit exits before the second process opens the checkpoint. Only the model
directory and request are needed for inference. The trial ledger records the
search for audit. This example uses synthetic data. The [64-story result](architecture/occurrence-acquisition.md#20-december-2026--native-relational-acquisition)
was a separate experiment.

The eight required bounds, in order, are documents, tokens per document,
paths per prefix, trials, rules, target positions including END, distinct
symbols and input bytes. A search that exhausts its budget before finishing
must be reported as incomplete. See the [acquisition contract](architecture/occurrence-acquisition.md).

## Read a prediction

The first output line is a header. Keep `engine_revision` and `checkpoint_id`
with the inputs. A package version alone cannot identify a run. Each subsequent
line answers one request in a fresh document, in input order.

* `max_tokens: 0` with `distribution: true` asks for the next distribution
  without appending a generated token. For occurrence models, pair
  `distribution.log_probs` with `distribution.vocab` from that same row.
* Inspect `distribution.evidence` and `distribution.links` for contributors
  and directed links. Handles belong to this document. `replay_equal` checks
  reconstruction. To test causality, [change a link and restore it](architecture/occurrence-acquisition.md#evaluation-boundary).
* To generate, send a positive token limit. A checkpoint can refuse a request.
  Check each row for `error`. The runner continues after a request error and
  exits with status 1 if any request failed.

```sh
printf '%s\n' '{"prompt":"A x B y A","max_tokens":3,"ends":1}' > "$d/requests.jsonl"
"$qlm" run "$d/model" "$d/requests.jsonl" --timings
```

## Choose a command

| Goal | Command | Scope |
|---|---|---|
| Verify text survives the source probe | `printf '3+5 π' \| "$qlm" source-check 128` | Byte limit on UTF-8 input. This tests reconstruction only. |
| Fetch a published checkpoint | `"$qlm" pull NAME` | Use a downloadable entry from [the registry](../checkpoints.json). The archive and unpacked files are verified. |
| Execute the whole composition | `"$qlm" run CKPT requests.jsonl` | The checkpoint determines the text policy and active reads. |
| Inspect a block or score stories | [Block and story examples](../README.md#the-embedding-native-block-from-the-command-line) | These select individual parts of a model. |
| Explore the historical counted operation | `"$qlm" trace "a girl named lily saw a cat ." --read after` | The built-in WG-001 demonstration uses no checkpoint. |

For the complete request fields, see [the Rust runner](../crates/qlm-cli/src/run.rs).
