# Program-read fixtures

Two models whose occurrence read is a supplied program, as plain data (`*.json`: the words, the bias of every outcome,
the read's policy and the library with its program), with their frozen cases (`*.jsonl`: `prompt`, `max_tokens`, and the
`words` to generate). `crates/qlm-cli/tests/program_read.rs` builds the models, saves them and runs the cases through
`qlm run`. `crates/qlm-block/tests/saved` uses `sentences` too.

| Fixture | Cases | What the program decides |
|---|---:|---|
| `sentences` | 78 | states a chain of transfers as one sentence, word by word, and ends it |
| `roles` | 256 | names the giver or recipient of the transfer a request selects by time and key |

The programs, the cases and their answers come from LARQL's NATIVE-016 fixture `closed` and NATIVE-018 `names` with the
NATIVE-019 factorial panel. They were written by hand and checked there: nothing was trained or fitted.
