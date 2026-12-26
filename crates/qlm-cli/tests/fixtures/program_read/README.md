# Program-read fixtures

Two native checkpoints whose occurrence read is a supplied program (`occurrence_read` version 4), with their frozen
cases (`prompt`, `max_tokens`, and the `words` to generate). `crates/qlm-cli/tests/program_read.rs` runs them through
`qlm run`.

| Fixture | Cases | What the program decides |
|---|---:|---|
| `sentences` | 78 | states a chain of transfers as one sentence, word by word, and ends it |
| `roles` | 256 | names the giver or recipient of the transfer a request selects by time and key |

The programs, the cases and their answers come from LARQL's NATIVE-016 fixture `closed` and NATIVE-018 `names` with the
NATIVE-019 factorial panel. They were written by hand and checked there: nothing was trained or fitted. The checkpoints
are migrated copies made by the `program_read` example. Each records the source checkpoint's id and manifest hash. The
sources use section version 25, which the engine refuses.
