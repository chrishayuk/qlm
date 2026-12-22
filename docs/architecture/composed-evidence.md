# Composed graph evidence

This is opt-in engine support. There is no change of default checkpoint. Native 1 and the historical B2Y package remain frozen.

## Stored choices

A format-3 checkpoint may carry a reuse policy in occurrence_read (a different tagged form from occurrence rules), a clause_read writer and a selected_read consumer. The writer runs before the consumer. Its output distribution is the input bit for bit. It records every addressed clause and a directed, weighted edge from the current token. Segment boundaries are supplied. A membership edge points at an occurrence, never at a pooled word. Character spelling extends the resulting word distribution. The base-word chain is not rerun as a character predictor.

The consumer follows relation names in model data with the shared weighted path address. A form repeated in one alternative counts once. A form shared by multiple alternatives stays outside that redistribution. The full graph retains each occurrence and relation. Settlement conserves the eligible words' joint probability unless a further contribution is configured. No semantic roles or answer labels are inference inputs. See [the loss register](status.md) for the remaining identity limitation.

The selections edit replaces the edges for one token. Its expected epoch, targets and finite positive weights are validated before mutation. The log distinguishes an explicit removal from a selection the writer has yet to make. A refused write cannot leave part of a new selection. A budget refusal is marked on the token. The clause writer alone never substitutes a guessed binding. Witnesses and edits are scoped to the session.

## Reproduction

Use a native checkpoint and prepared text manifests. The Rust request structures in qlm_block::fit::reuse and qlm_block::fit::clauses declare the parent ID, splits, settings and limits. The synthetic fixture in crates/qlm-block/tests/clause_fit.rs acquires both reads, persists the writer, follows its edges, and checks spelling and replay.

```sh
cargo test -p qlm-block --test reuse_fit --test clause_fit
cargo test -p qlm-block clause_read
cargo run -p qlm-cli -- fit-reuse reuse.json reuse-output "$CREATED"
cargo run -p qlm-cli -- fit-clauses writer.json writer-output "$CREATED"
cargo run -p qlm-cli -- run writer-output
```

The writer request must identify the actual input checkpoint. The graph consumer can also be installed by the Rust sections writer. Checkpoints without the optional policies use their existing stage sequence. Rule-based occurrence readers with prompt-specific vocabulary rebinding cannot be combined with fixed writer tables. The session spelling test covers in-memory spelling over the base-word chain. The format-3 allow-list still excludes spelling tables.
