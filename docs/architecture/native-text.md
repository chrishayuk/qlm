# The text as a Knotrail graph

Status on 30 December 2026: on a branch, not merged. Four fits use it. `qlm run` and the public API do not yet.
Everything here is compared with the baseline `c4333566`.

## What it is

A session's text is a Knotrail `ordered2` store and the commit it is at. `qlm-block/src/text` has no graph type of its
own: it says what a text is made of, writes lists of Knotrail's `Edit`, and reads Knotrail's `Graph`.

| occurrence | its ordered row |
|---|---|
| Text (`next`, the next unused identity) | `holds` each Sentence |
| Sentence | `holds` each Token, then `clause` to each Clause once it is complete |
| Token (`word`, `mode`) | `is` its Form, and on the last Token `choice` to the Choice |
| Clause | `holds` its Tokens |
| Choice | `selects` each Clause, with a weight |
| Form | nothing; its identity is that of the vocabulary row |

- The order of the text is the order of the rows. No edge, index or proof says it a second time.
- One push is one commit. A refused commit changes nothing. To undo is to go on from an earlier commit.
- The choice of Clauses is written, then read. A use of it can be redirected, removed or put back with Knotrail's edits.
- Values that a model's tables give for a word are read from the tables, not copied onto Tokens.

## What was checked

| check | result |
|---|---|
| Recorded answers, native model | 200 of 200: every generated id the same |
| Recorded answers, composed model | 800 of 800: every generated id the same, and all 600 recorded distributions as printed |
| Five fitted models over 796 words of story openings | every log-probability the same, bit for bit |
| Composed model, one use of a choice redirected or removed | largest change 1.66 and 1.55 nats; put back, the first prediction exactly |
| Clause and selected reads fitted again from the registered requests and corpora | the recorded models: 23 arrays each, and every setting |
| Saved, and opened in a store of its own | same state, same occurrences; a damaged copy and an identity that is gone are refused, and no identity is given out twice |
| Letting history go | same state, same identities; going back past it is refused |

The recorded answers were read in one process for each model. Not covered by the first two rows: the evidence, identity
links and edits that `qlm run` also prints. They name nodes of the present working graph, so their form has to change
when the API moves.

## What it costs

One run on one machine that was also doing other work, so times are approximate. Composed model.

| words | prediction before | prediction now | push now | memory, all history kept | memory, 16 MB limit |
|---:|---:|---:|---:|---:|---:|
| 500 | 1.7 ms | 1.2 ms | 0.3 ms | 14 MB | 14 MB |
| 1,000 | 2.2 ms | 1.8 ms | 0.5 ms | 44 MB | 11 MB |
| 1,500 | 1.9 ms | 1.8 ms | 0.5 ms | 86 MB | 5 MB |
| 2,000 | 2.2 ms | 2.3 ms | 0.6 ms | 140 MB | 12 MB |

Each prediction reads the whole text, so its cost grows with length. The present text alone is about 1.1 MB at 2,000
words. Knotrail's `compact` keeps every ancestor, and no public call drops them, so `Text::forget_history` writes the
present text as the first commit of a new store (about 6 ms at 2,000 words). That is a workaround for an upstream gap
([U-7](persistence.md#upstream-gaps)). A commit from before it can no longer be returned to.

## What moved and what is left

Moved: the readout fit, the exact mixture fit, the clause read's fit and the selected read's fit. Deleted with them: the
composed session's exact observer and its candidate allowance, and the clause read's movable placing of uses. A
shuffled control of the clause fit now draws by a word's place in the text and not by its node number, so its
draws differ from earlier ones. The read itself is unaffected.

The branch adds more production code than it removes, because the present engine still runs beside it. **It is not a
reduction until the callers move and the old path goes in the same pull request.** Until then no session holds both.

A model must be fitted and run on the same graph (rule 7), so the switch of the fits does not land alone: steps 1 to 3 are
one pull request.

1. The reuse fit. The text reads every named path and gate input, copy runs and shuffled controls included, as the
   present engine does (bit for bit over 165 words, with weights made up for the test). Paths that a request declares
   beside the named ones are refused: they name relations of the working graph. No kept model has one, so either
   declarations name the text's own roles, or their owner retires them.
2. `qlm run`, the API and Python: edits as Knotrail edits, evidence that names occurrences of the text, one format change.
3. Delete what those callers held up: `token_graph`, `story`, the working graph's order, regions, journal and
   difference, and replay of a session from its log.
4. Capability calls (`invoke`, `cycle`): decide which are needed, then write them on the text.

Step 3 cannot finish while anything still runs on the working graph. That is slots, the numeric read and spelling.

## Decision needed: slots, the numeric read and spelling

| | slots | numeric read | spelling |
|---|---|---|---|
| Production lines at the baseline | about 4,700 | about 6,100 | about 1,000 |
| The five models fitted by this engine | none has it | none has it | none has it |
| The sixth kept model, `97cd2d6f` | has it, learned | has it, learned | has it, learned |
| A command that fits it | none (DB-96) | none (DB-96) | none (DB-96) |
| Pairs of prompts in which only one stated fact differs, and the answer moved | 7 of 10 | 9 of 10 | 4 of 9 |

`97cd2d6f` is kept over a stand-in base that nobody fitted, because the present engine cannot run its own base. **Its
slots, spelling and numeric read were learned**, by research programs outside this engine. The last row was recorded on
the engine tagged `archive/model/nr7-reference`, with its own base. Some pairs should not move: one of the slot pairs and
one of the numeric pairs change an irrelevant fact, and five of the spelling pairs only mention an unknown name. The
record shows that the answers depend on the facts, not that they are right: some are wrong.

What each is for: slots keep the latest value of a named thing and its earlier versions; the numeric read computes with
quantities stated in the text; spelling writes words outside the vocabulary.

- **Retire them from `main`.** The working graph can then be deleted. `main` loses three learned capabilities that
  nothing here replaces; they stay runnable at the archive tag. Each would return as a computation on the text, with
  a command that fits it.
- **Port them first.** About 11,800 lines have to be understood and rewritten, probably to far fewer. Nothing is lost,
  the 80 recorded answers are the test, and two engines exist meanwhile (never in one session).
- **Keep them where they are.** The working graph stays, and this work cannot finish.

This is a choice about capability, not only about unused code, so it is the owner's.
