# Program-read fixtures

Two native checkpoints whose occurrence read is one supplied program (`occurrence_read` version 6, one member), with their frozen
cases (`prompt`, `max_tokens`, and the `words` to generate). `crates/qlm-cli/tests/program_read.rs` runs them through
`qlm run`.

| Fixture | Cases | What the program decides |
|---|---:|---|
| `sentences` | 78 | states a chain of transfers as one sentence, word by word, and ends it |
| `roles` | 256 | names the giver or recipient of the transfer a request selects by time and key |

The programs, the cases and their answers come from LARQL's NATIVE-016 fixture `closed` and NATIVE-018 `names` with the
NATIVE-019 factorial panel. They were written by hand and checked there: nothing was trained or fitted. The checkpoints
are migrated copies made by the `program_read` example. Each records the source checkpoint's id and manifest hash. The
sources use section version 25, which the engine refuses. The source's weight (0.875) is the member's `lambda`, with
the whole share: supplied, not fitted. The copies were rewritten on 27 Dec from the same sources when the read became a
mixture of members (version 4 to 6): the arrays, vocabularies and capabilities are unchanged, and so are the frozen
cases. `crates/qlm-cli/tests/program_mixture.rs` fits the weights of a read of two of these programs.
