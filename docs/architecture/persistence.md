# Saving a model as a Knotrail graph

**Status: proposal, tested in a trial outside this repository. Checkpoints are still what the engine loads and writes.**

On 29 December 2026 the owner paused format 3 and asked whether QLM needs a persistence format of its own. This page
gives the answer that a trial reached, on the released Knotrail 0.10.1 with its `sqlite` feature, through its public
interface only.

**Finding.** A saved model can be one revision of a Knotrail graph, with its numbers inside the graph, and
`qlm-format` can then be deleted. Fitting has to publish into a repository first; that is not built.

## What a saved model is

| What | In the graph |
|---|---|
| Words | A node each, in order under one Vocabulary. END is a node of its own |
| Learned arrays | A Table that uses the Vocabulary it follows and says what its rows and columns are. Its numbers are blocks of bytes, least significant byte first |
| Slots, spelling | Typed settings and tables at keys. A rule about a word uses that word's node |
| Numeric read | Typed settings, gates, lexicon, address table, policy parameters and templates. A program it may apply is a use of that program |
| Programs | A node each, named by content id, which uses the programs it calls. The id is checked again when it is read |
| Steps | Their place, what they read and write, and their operator's settings and tables |
| Graph calls | The declaration as typed records. What they report as their origin is the revision that was opened |
| Identity | The pin of the revision, which its caller supplies. The state pin names the content alone |

A document's slot versions and other working state are not part of a saved model, and are not in it.

**Counts stay in columns.** A counted continuation is a relation between a context and a word. As a use of its own it
would take about 60 bytes by Knotrail's own measurements, against 16, so the 49 million of the composed model would need about 3 GB and not 0.8. A table
of counts uses its Vocabulary, so it is refused when the words or their order change.

## Evidence

Each reopening was in a new process, given the repository and a pin.

- **The composed model `6148019a`:** all 800 recorded answers, byte for byte apart from the engine revision label, with
  the checkpoint folders blocked by the operating system and a control read that failed.
- **A model with slots, spelling, numeric read, policy, templates and mask terms** (the learned data of `97cd2d6f` over a
  stand-in base that nobody fitted): all 80 answers, on the same terms. This shows persistence, not quality.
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
| Peak memory when opened | 1.69 GB | 1.65 to 1.66 GB |
| Changing one learned number | a whole new checkpoint | 1.2 MB |

The machine was busy, so the times are rough. Publishing took 3 s and 4.2 GB at peak, because the draft and the finished
commit are both held.

## What happens to `qlm-format`

| Part | Lines, all | Outcome |
|---|---:|---|
| `checkpoint`, `native`, `npy`, `assemble` | 1,148 | Delete. A revision, its pins and typed nodes replace them |
| `pull` | 312 | Move to the CLI: it fetches a published file and checks its digest. It then fetches a repository |
| `canonical`, SHA-256 | about 100 | Move to `qlm-block`: programs and policies name their content with them |
| `text` | 80 | Move to `qlm-block`'s text layer |
| `Error`, `Array`, the engine revision | about 150 | The errors go. The rest moves to its users |

`qlm-block/src/sections` (4,029 lines with comments) is the other half of the format, and most of it is replaced too. The
trial, which writes and reads everything in the table above, is 2,600 lines.

**What stays QLM's:** what each node means, the checks that a model is one this engine can run, and which revision to
open. It keeps no revision system, file format or recovery code.

## Before it can replace checkpoints

1. **Fitting publishes a revision.** Every fit writes a checkpoint today, and a refit starts from its parent's files.
2. **Training provenance** (sources, exposure, parent, engine revision) needs nodes. The trial does not save it.
3. **The base's optional parts** that no current model has: memory, separate values and per-query band offsets.
4. **The selected read's slot table** is made from a `Checkpoint` at load. It has to be made from the model.
5. **Consumers that read `manifest.json`** ask the engine: Workbench's list, the release tests and the parity scripts.
6. **The stable models** are published again from their archived checkpoints, once, by a tool that is not kept.

## Risks

- **Knotrail calls its file format experimental.** A later release may not open these files. The exact version is pinned,
  and moving to another would mean publishing the models again from a build that still reads the old files.
- **Dependencies.** `sqlite` brings SQLite and its bindings into every build that opens a model.

## Upstream gaps

- **U-3: publish a graph without holding it whole.** `ordered2::load` takes rows as they come, but the finished commit
  holds every pack in memory until it is published. *Use:* a model of 0.8 GB. *Workaround:* none, 4.2 GB at peak. *Proposed:*
  publication that writes each part as it is complete. *Cost:* memory in proportion to one part.
- **U-4: remove what an interrupted publication left.** `Repository::unreferenced` lists the files, and the caller deletes
  them while nobody else is packing, which it cannot know. *Proposed:* a call that removes them under the repository's
  own lock.
- **Resources outside the graph** are named by digest and length but neither stored nor verified. QLM does not need them
  while its numbers are in the graph, so this is not a request.
