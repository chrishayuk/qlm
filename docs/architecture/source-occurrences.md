# UTF-8 source occurrences (temporary probe)

The source layer must preserve the distinction between two inputs before any lexical
interpretation. For example, a decomposed accent, a precomposed letter and the literal
replacement character each survive exactly. Invalid UTF-8 and excessive byte counts
refuse the whole input. No normalisation, trimming, symbol table or learned alphabet is
needed to recover the text.

Run `qlm source-check MAX_BYTES < input`. The command writes the reconstruction to
stdout only after checking every byte. It measures source fidelity only.

## Contract

* The element is a source occurrence. `compose::source::SourceText` owns only a
  `Document`. Its graph holds one Token per Unicode scalar. Labels are the scalar
  value plus one to reserve the standalone END value. These sparse values are local
  to the source representation. They cannot index a dense vocabulary.
* `Document::push` writes each occurrence and the shared sequence links.
  `Graph::token_sequence` determines read order. `copy_span` takes inclusive
  endpoints from the same document. Different spans may share nodes without
  selecting a segmentation. Handles are local to the graph.
* This is a representation step for any UTF-8 input. No scoring, selection,
  execution policy or learning is introduced. Lexical proposals will need the
  ordinary addressing and selection contracts.
* For n scalars the source uses n Tokens and n−1 sequence edges for nonempty
  input. The caller's byte limit bounds n. Each standalone append validates
  the prefix again, so construction can take quadratic work.

## Integration boundary

This is a [rule 9 exception](status.md#occurrence-and-sequence-audit) owned by
tokenisation. If the probe remains unattached by native-0b, delete `SourceText`
and `qlm source-check`. Before attachment, move scalar values into a separate
typed character field. Never put a scalar in the ordinary word ID. Require a
caller work limit, cancellation and typed append refusals with no partial writes.

This check leaves existing model input untouched. The tokenisation owner must
connect source occurrences and candidate spans within the ordinary working graph.
Do not keep a second document alongside the session. Replace the lossy native
text boundary once acquisition and execution can use the same occurrences.
Before closing F1 and N-D, require unseen and repeated names to remain separately
addressable through prediction, generated copies, logged edits, replay and reload.
Measure held-out bits per original byte, peak memory, graph growth and throughput.
Keep B2Y frozen. Learned segmentation remains a research question.
