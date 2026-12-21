# QLM command line

[README](../README.md) · [Workbench](WORKBENCH.md) · [Roadmap](../ROADMAP.md)

These commands target [57839f59](https://github.com/chrishayuk/qlm/commit/57839f59d9045104b27add8ddcaf1708e6cb7a39).
Run them in a POSIX shell at the repository root with Rust and Cargo installed.
`qlm fit` is newer than that revision. Use the checkout binary throughout. Older releases and the top-level help at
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

## Fit a base model

`qlm fit` builds the DEL4 base model from prepared text: embedding, relevance, exact memory, readout and mixture, in
that order, saved as one [format 3 checkpoint](architecture/del4-native-format.md#fitted-by-the-command).

```sh
"$qlm" fit request.json --plan
"$qlm" fit request.json "$d/base" "$d/progress.jsonl" 2026-12-21T00:00:00Z
"$qlm" run "$d/base" requests.jsonl
```

Start from [the example request](examples/fit-request.json). Replace its three digests and file names. The request is
the whole declaration. Every field is required, an unknown field is refused, and nothing has a default.

* **Sources.** Each split names a manifest, the sha256 you expect of it and a role in it. The role's entry gives
  `text`, `text_sha256` and `story_ids_sha256`. The text has one tokenised sentence on each line, and
  `<text>.story` beside it has the document id of each line. No document may appear in two splits. Manifest paths are
  relative to the folder you run in.
* **Shape.** `model` declares the arm and the composition. This command builds arm `F1` with `["exact_memory"]` and
  refuses any other.
* **Vocabulary.** Words seen fewer than `min_count` times in the statistics split share the `<unk>` row, which is
  always present. At `min_count` 1 that row has no evidence unless the text holds a literal `<unk>`. The plan shows
  the count as `statistics_unknown`.
* **Limits.** `at_limit` says what a stage does when its iterations run out: `fail`, or `keep` the best estimate and
  record that it did not converge. Each budget must cover the sizes that `--plan` prints.

`--plan` reads and checks the sources, prints those sizes and fits nothing. A fit writes one JSON object a line to
PROGRESS, with the time, the memory held so far and each iteration's objective. OUT and PROGRESS must not exist.

Ctrl-C stops the fit with a refusal that names the stage, and leaves no output folder. The readout and the mixture stop
at the next row or evaluation. The embedding, relevance and exact memory stages finish first. A second Ctrl-C ends the
process at once.

### Count a finished base's exact memory from another text

A request with a `parent` takes a finished base instead of fitting one. Its first stage counts the exact memory from the
splits in `text`, fits the two mixture weights on `heldout` and saves a new checkpoint. Everything else is the parent's. The
command and `--plan` are the same. Start from [its example](examples/fit-recount-request.json).

* **Parent.** `path` and the `id` you expect it to have. It must be a format 3 checkpoint whose composition is
  `["exact_memory"]`. A stage over the memory was fitted to the memory this replaces, so such a parent is refused.
* **Settings.** The memory's order, discount and floor and the mixture's floor are the parent's. The request cannot
  state them.
* **Vocabulary.** The parent's. A word it does not hold is read as `<unk>`. The plan gives each split's `words` and
  `unknown`.
* **Documents.** Every document of every split counts, in the order given. None may also be in `heldout`.

The text is encoded as it is read. Ctrl-C stops this request while it reads, while it counts and while it fits.

### Count word associations over a finished base

`word_associations` in a request with a `parent` counts which words the stories of a text hold together, against chance.
It can stand beside the memory's three fields (`text`, `heldout` and `mixture`), or without them. A stage that is not
declared is not run, and the copy has what the parent has.

```json
"word_associations": {
  "text": [{"manifest": "population.json", "sha256": "<sha256>", "role": "statistics"}],
  "settings": {"forms": "letters", "common": 100, "smoothing": 5, "class_smoothing": 1, "classes": 256, "rounds": 40,
    "limits": {"stories": 400000, "pairs": 2000000000, "entries": 3000000}},
  "read_text": [{"manifest": "stories.json", "sha256": "<sha256>", "role": "stories"}]
}
```

* **Evidence.** `forms` says which words can give evidence: `letters` for words of letters only, or `any`. The `common`
  most frequent words give none.
* **Classes.** The words' classes are made from the parent's own embedding by k-means. A request cannot supply them.
* **Entries.** The table keeps the `entries` pairs that differ most from the value of their classes, by expected count.
* **`read_text`** names the splits a read over the table will be fitted on. A document of theirs in the counted text is
  refused, by its id and by its words. It must name at least one split.
* **Order.** The memory comes before a read, and so do the associations. A parent with a read is refused.

The plan and the report give the parent's `parent_readout`, which says whether its readout fit converged.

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
| Fit a base model from prepared text | `"$qlm" fit REQUEST OUT PROGRESS CREATED` | One arm and one composition. See [above](#fit-a-base-model). |
| Verify text survives the source probe | `printf '3+5 π' \| "$qlm" source-check 128` | Byte limit on UTF-8 input. This tests reconstruction only. |
| Fetch a published checkpoint | `"$qlm" pull NAME` | Use a downloadable entry from [the registry](../checkpoints.json). The archive and unpacked files are verified. |
| Execute the whole composition | `"$qlm" run CKPT requests.jsonl` | The checkpoint determines the text policy and active reads. |
| Inspect a block or score stories | [Block and story examples](../README.md#the-embedding-native-block-from-the-command-line) | These select individual parts of a model. |
| Explore the historical counted operation | `"$qlm" trace "a girl named lily saw a cat ." --read after` | The built-in WG-001 demonstration uses no checkpoint. |

For the complete request fields, see [the Rust runner](../crates/qlm-cli/src/run.rs).
