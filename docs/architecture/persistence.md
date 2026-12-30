# Saving a model as a Knotrail graph

**Status: the only way a model is saved. `qlm-format` and its formats 1, 2 and 3 are deleted.**

One revision of a Knotrail graph holds a whole model. It uses the released Knotrail 0.10.2 with its `sqlite` feature,
through its public interface only. The owner authorised this on 30 December 2026.

## What a saved model is

| What | In the graph |
|---|---|
| Words | A node each, in order under one Vocabulary. END is a node of its own |
| Learned arrays | A Table that uses the Vocabulary it follows and says what its rows and columns are. Its numbers are blocks of bytes, least significant byte first |
| Slots, spelling | Typed settings and tables at keys. A rule about a word uses that word's node |
| Occurrence read | All three forms. A word that a rule or a program names is a use of that word's node, and the program it runs is a use of that program |
| Numeric read | Typed settings, gates, lexicon, address table, policy parameters and templates. A program it may apply is a use of that program |
| Programs | A node each, named by content id, which uses the programs it calls. The id is checked again when it is read |
| Steps | Their place, what they read and write, and their operator's settings and tables |
| Graph calls | The declaration as typed records. What they report as their origin is the revision that was opened |
| Meaning | Each part says the engine's own versioned names for it, such as `slots/1`. Another name is refused, so an old revision cannot run under new rules in silence |
| Identity | The pin of the revision, which its caller supplies. The state pin names the content alone |

**Nothing in a revision goes unread.** Opening notes every node, property and use that a reader asked for, and refuses the
model if anything is left over. No list of known names is kept beside the readers. A use with another port, weight or
origin is refused too, and so are settings that say more than their type takes in. Programs beside a composition
that uses none of them are refused too. Two kinds of model hold programs that `qlm run` does not run, each for a caller:
one with programs and no composition, over which `qlm_block::invoke::scoped::language::compose` declares graph calls (`qlm
run` refuses it), and one with a fitted address, by which a Python caller chooses a program
(`qlm.load(PATH).capability_address` and `.capabilities`).

A document's slot versions and other working state are not part of a saved model, and are not in it.

**Counts stay in columns.** A counted continuation is a relation between a context and a word. As a use of its own it
would take about 60 bytes by Knotrail's own measurements, against 16, so the 49 million of the composed model would need about 3 GB and not 0.8. A table
of counts uses its Vocabulary, so it is refused when the words or their order change.

## Where a model comes from

No model is saved or opened without its provenance. One node names the engine's revision and the digest of the program that
ran, when, and the digest of everything the model learned from. It has a record for the base model and for each section:
who wrote it, its sources by path and digest, and what the fit measured. A source is one node, however many records use it,
and a record uses the node of the part it is about. A part without a record is refused, and so is a record of a part that
is not there.

## Tests

`crates/qlm-block/tests/saved` makes small models, saves them, opens them again and compares every probability bit for bit.

| Capability | Made by | An edit of the saved graph that changes the answer |
|---|---|---|
| Base model, with read values, query bands and key-value memory | the test | a number of the tables |
| Slots, spelling, numeric read | the test, through a file | a slot setting, the copy weight, the value gate |
| Evidence step, copy step, each alone too | the test | the read's scale, the copy's threshold |
| Programs, their address and contracts | the test, by acquisition | two programs that change names are refused |
| Graph calls | the test, by declaration | the gain |
| Reuse form, clause read, selected read, exact memory | the test | a weight of each |
| Read policy, templates, yes-or-no answers | the test | the policy's weights, the answers' smoothing, the gate |
| Rules and program forms of the occurrence read | the test | the word that a rule or program points at |

**In processes of their own** (`cold.rs`): slots, spelling, the numeric read, the copy step, the evidence step and graph
calls are each published, and a new process that is given only the path and the revision gives the same probabilities.
One edit changes what the model finds likeliest, a second undoes it exactly, and the first revision never changes.

**All eight rules that wait for a word are read** (`occurrences.rs`). Each has a text on which it decides the likeliest
word. Pointing the rule at another word lowers that word's probability, and pointing it back restores every bit.

**A model that opens can answer** (`extremes.rs`). Every real number that a node of the test models has, and the first,
middle and last number of each table of real numbers, is set to ten values between -1e300 and 1e300. Each is refused at
opening, or every distribution still adds up to one. This found numbers that opened and then failed at a later word: a
strength of 1e6 in the spelling memory, a copy weight outside [0, 1], an identity weight of zero, and in tables an
embedding, a projection or an evidence weight of 1e300 and a scale of 5e-324. They are refused now. The learned numbers
of an embedding, the copy step and the evidence step are at most 1e6, what they are divided by is at least 1e-6
(`src/bounds.rs`), weights on log-probabilities are at most 1e6, the spelling strength at most 700, rates of decay lie in
[0, 1], and what the copy step adds to every probability is at most 1e-6 over all words. One exception is a budget: a
document can need more identity candidates than the model allows, and the read that reaches it is refused.

The other tests refuse damage at 40 places of a pack, a missing pack, an unknown revision, a revision that holds something
else, another meaning, a missing or unknown part, anything that nobody reads, and a second writer that read an older
revision.

`meanings.rs` pins the answers of eleven small models beside the meaning names of their parts, to nine decimal places. If
an operation changes those answers, the test fails until the operation has a new name. It sees only what those models do.
The capability address and the execution contracts have names too, but no answer there depends on them.

**What an interrupted save leaves.** Knotrail moves the branch only when everything is on disk. A stop before that leaves a
repository without this model, and perhaps a pack that nothing names. Opening it is refused. Saving to the same path is
refused too, because `save` never writes over a file: remove the files first. A stop after that leaves the whole model.

## Evidence on the large models

The frozen models are too large for a test. A tool outside `main` published them (tag
`archive/model/format-3-publisher-2026-12-30`, pushed before Guardian had confirmed it), and `tests/release/frozen.py`
opens the results.

| Model | Checkpoint | Revision |
|---|---|---|
| DEL4 native 1 | `d551bac5` | `71959c43d768260a799585eb2d3355e0e72c2d352760ab2ec542f015b0a41bcc` |
| Composed | `6148019a` | `2ff0742664d12906d761e4fd5cca8f630dfd38ffa9b9c85bd42ef7ce46d612a4` |
| Learned slots, spelling and numeric read of `97cd2d6f` over a stand-in base | `97cd2d6f` | `a9559cb0fede7177e4547f7dab9c2537d9674549b477270bb7275a58595ef866` |

- **The 1,000 recorded answers** (200 and 800) are exact, twice, each time in a new process. The script puts back the
  recorded engine revision and the model's old name, counts how often that name stands there (400 and 2,800), and accepts
  no other difference. The recorded digests did not change.
- **The third model:** 9,009 distributions over its 80 requests are bit-identical to those read from the checkpoint, and
  so is their evidence apart from the model's name. 45 arrays with 25,992,582 numbers are equal by their bits, and
  154,931 slot weights equal those the archived engine 4e8b2ec7 prints. Nobody fitted its base, so its answers say
  nothing about quality, and they are not the 80 answers recorded for `97cd2d6f`. Only the archived engine gives those.
- **Copy and evidence steps** are shown on built models only. No saved model that this engine can read has them.
- **Nine registered fits of real size**, started from published parents (`tests/release/refits.py`): each reported
  the learned numbers and stages recorded for it. A new process opened the saved revision: its vocabulary, every array
  (21 to 23) and the settings of its parts equal those of the checkpoint the fit wrote when it was registered, the arrays
  by their digests. It answered in another process.

## Evidence from the trial

This module began as a trial outside the repository.

Each reopening was in a new process, given the repository and a pin.

- **The composed model `6148019a`:** all 800 recorded answers, byte for byte apart from the engine revision label, with
  the checkpoint folders blocked by the operating system and a control read that failed.
- **A model with slots, spelling, numeric read, policy, templates and mask terms** (the learned data of `97cd2d6f` over a
  stand-in base that nobody fitted): all 80 answers, on the same terms. This shows persistence, not quality.
- **Rules and program forms of the occurrence read**, from the engine's own checkpoints: equal answers. In the saved
  graph, swapping two of a program's words changes the words written in 6 of 6 answers. Pointing a rule at another word
  changes one prediction in six for 3 of the 8 rules. The tests above show the other 5.
- **Meanings:** an older and an unknown one on each part of the two large models, each refused for that reason.
- **Without write access** to the files or their folder, the model opens and gives the same 80 answers.
- **Programs, graph calls and steps:** 6 tests on small models and the engine's own fixture, with equal probabilities.
- **What was learned still matters.** One slot count, one spelling count and one numeric gate count were each changed in
  a revision of its own. The slot count moved 1 answer and the gate count 27, all of them answers in which that read
  acted. The spelling count moved the letters of 48 prompts. The first revision's answers stayed exact each time.
- **Refusals:** words swapped or changed, a missing block, an unknown property, use, stage or step, a number that is not
  finite, a program under another's name, damaged and missing files, an unknown pin, and an edit from a revision that
  is no longer the newest.
- **Kills at random moments**, in 24 first publications and 60 edits. After an edit the old revision was always exact.
  A first publication that had not finished left files that refuse to open, or a complete revision. Every
  publication that had been acknowledged was exact. 21 edits were cut short and 39 had finished.

| Composed model | Checkpoint | Repository, blocks of 16,000 bytes |
|---|---:|---:|
| Size | about 805 MB | 812 MB |
| Open until ready | 8.7 s | 5.4 to 6.4 s |
| Peak memory when opened | 1.69 GB | 1.65 to 1.67 GB |
| Changing one learned number | a whole new checkpoint | 1.2 MB |

The machine was busy, so the times are rough: in the last run, beside two builds, opening took 19 s. Publishing took 3 s and 4.2 GB at peak, because the draft and the finished
commit are both held.

## Which parts may stand together

Checked when a model is saved and when it is opened (`qlm_block::sections`):

- The composition lists each part that is a stage exactly once, innermost first, and nothing that is absent. Spelling is
  outermost, because it extends the vocabulary. Only the numeric read stands above it, and it needs spelling.
- The exact memory and its mixture come together. A prefix of the exact memory's history needs the exact memory, slot rules need
  slots, a read policy needs the numeric read, and templates need the policy.
- The capability address and the execution contracts name programs of the model's own library. So do the numeric read and
  an occurrence read that runs a program. The library is not empty, and every program has the id it is named by.
- Graph calls stand alone over the base and the library.

## What a fit records

- `population` is the SHA-256 of the compact JSON array `[[role, manifest sha256], ...]` for the statistics, readout and
  held-out splits, in that order. It covers all the text the model saw. For a refit it covers
  `{"heldout":[role, sha256],"parent":id,"text":[[role, sha256], ...]}`.
- `request_sha256` is over the request file's bytes. The same settings in another layout give another revision.
- The exact memory counts every document of the statistics and readout splits, whole. `readout_fit.sentences` limits only
  the readout's rows. The record says this in words, with the number of documents.
- A refit names its parent's revision and what it replaced.

## What replaced `qlm-format`

| Part | Outcome |
|---|---|
| `checkpoint`, `native`, `npy`, `assemble`, and the half of `sections` that read and wrote them | Deleted. A revision, its pins and typed nodes replace them |
| `pull` | Deleted, with its command. It fetched the published bc and fr checkpoints. Release v0.2.2 still can |
| `canonical` and SHA-256, the text layer's file reading, the engine revision | Relocated to `qlm-block`, which was their only user |

**What stays QLM's:** what each node means, the checks that a model is one this engine can run, and which revision to
open. It keeps no revision system, file format or recovery code. It does own a schema: labels, roles, how numbers are laid
out in blocks, and the meaning of each part.

## What is not done

- **Copying a model.** It is a small file and at least one pack whose name contains the file's, so renaming one breaks it,
  with a clean refusal. Copy the folder, or publish into a new one. The CLI has no export (Knotrail's `backup`) yet.
- **The largest model this machine can publish** is not measured. Publishing held about five times the model's size (U-3).

## How a model is opened

**The rule, set by the owner on 30 December 2026: a model that is opened to be read is opened with `Repository::look` and
`Verify::Now`.** The whole file is then verified before any of it is used, and nobody needs to be allowed to write it. The
engine has one function for it, `saved::revision::look`, and `saved::open` uses it.

A program that publishes an edit opens the repository to write, and verifies the whole file first as well. Otherwise it could
publish on top of damage that its edit did not happen to read. With one bit flipped at any of the places tried in a small
model's file, both kinds of opening refuse it.

The composed model gave 800 of 800 equal answers this way and held 1.67 GB at most.

## Moving from Knotrail 0.10.1 to 0.10.2

The same trial code, built with each release, saves both models under the same commit and in byte-identical files. Each
release opens what the other one wrote. In all four combinations the 800 answers of the composed model are equal to the engine's
own from the checkpoint, and so are the 80 of the model with slots, spelling and numeric read. On 0.10.2 the first revision
is unchanged after an edit, all 22 changed meanings are refused, and every damaged, missing or interrupted file is refused.

## When the pinned Knotrail changes

Knotrail refuses a file of another format by name and leaves it as it is. So a change of the pinned version either opens the
models of the old one, shown by equal answers from the same files, or it changes the file format. Then the same pull request
publishes each kept model again, from a build with the old version, and shows equal answers. No reader for the old format
stays in the engine.

## Risks

- **Knotrail calls its file format experimental.** 0.10.2 and 0.10.1 open each other's files, but a later release may not. The exact version is pinned,
  and moving to another would mean publishing the models again from a build that still reads the old files.
- **Dependencies.** `sqlite` brings SQLite and its bindings into every build that opens a model.

## Upstream gaps

- **U-3: publish a graph without holding it whole.** `ordered2::load` takes rows as they come, but the finished commit
  holds every pack in memory until it is published. *Use:* a model of 0.8 GB. *Workaround:* none, 4.2 GB at peak. *Proposed:*
  publication that writes each part as it is complete. *Cost:* memory in proportion to one part.
- **U-4: remove what an interrupted publication left.** `Repository::unreferenced` lists the files, and the caller deletes
  them while nobody else is packing, which it cannot know. *Proposed:* a call that removes them under the repository's
  own lock.
- **U-5: reads that stay slow after `look` with `Verify::OnRead`.** Each read of an occurrence costs about 7 µs more, and
  reading it again costs the same. On 100,000 occurrences of 100 bytes a later pass takes 92 to 114 ms after `Verify::Now` or
  `Repository::open`, and 938 ms here. The documentation says that an object read once stays in memory. *Use:* opening a
  model from files it may not write. *Cause, from Knotrail's maintainers:* `look` reads everything
  into memory with either setting, and `OnRead` then computes each object's digest at every read. *What QLM does:* `look`
  with `Verify::Now`, which is the right choice there and not a stopgap. They plan a fix or a corrected sentence after 0.10.2,
  which is as slow: 860 to 1,060 ms, against 127 to 159 ms after `Verify::Now`.
  *Reproduction:* `repro/look-on-read` in the trial, public calls only.
- **U-6: Windows** ([knotrail#163](https://github.com/chrishayuk/knotrail/issues/163)). Knotrail lists Windows as not yet shown. *Shown here with 0.10.2, on GitHub's `windows-2022` runner:*
  `publish_packed` fails with "Access is denied", because it syncs the folder by opening it as a file. It leaves a repository without a revision behind. A model that Linux
  saved opens and gives the same probabilities. That opening leaves `-wal` and `-shm` files beside the model, which it does
  not on Linux. *Expected by Knotrail's maintainers from the source, not shown:* a model does not open while a writer has it
  open or was stopped, nor in a folder that cannot be written. *Workaround:* none. On Windows, open a complete copy with its
  pack, made after the writer closed, in a folder that can be written. *Proposed:* publication and `look` on Windows, with a
  stated guarantee and the repository's tests run there. *It would close* DB-101.
- **U-7: keep a graph without its earlier commits.** `ordered2::compact` keeps every ancestor of what it keeps, and no public
  call drops them. *Use:* a session that commits every word. At 2,000 words the history holds 140 MB and the present text
  about 1 MB. *Workaround:* [`Text::forget_history`](native-text.md) reads every occurrence and row and writes them as the first commit of
  a new store. The graph's state pin is the same, the commit's is not, and earlier commits can no longer be returned to.
  *Proposed:* a compaction that keeps the given commits and names, without holding, their parents.
- **Resources outside the graph** are named by digest and length but neither stored nor verified. QLM does not need them
  while its numbers are in the graph, so this is not a request.
