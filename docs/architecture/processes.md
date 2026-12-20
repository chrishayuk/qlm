# Processes: pre-training, mid-training, inference

All three use [one Rust implementation](principles.md#rust-only-model-lifecycle).
The CLI must work without Python. Fit-time observations use the same graph state,
addressing, execution and decisions as inference. A separately reconstructed history
cannot supply training rows.

| process | input | changes | output |
|---|---|---|---|
| **pre-training** | text corpora | the model graph: representations, roles, statistical transitions, address scorers, readout | a checkpoint (FBLOCK with sections) |
| **mid-training** | examples, curricula, stories with answers | the model graph: capabilities (acquired, verified, promoted, merged), semantic effects, capability addressing | capability libraries (checkpoint section `capabilities/1`), a fitted capability address (`capability-address/1`) and effects, all content-addressed; libraries merge by identity |
| **inference** | a document | **only the working graph**: token nodes, typed nodes, edges, results | predictions and text, with provenance |

**Integration is architectural, not a pipeline.** A capability acquired in mid-training is available to inference
once it is in the model graph. Language addresses it, binds it to working-graph nodes, executes it and writes its
result. No wrapper layer or extra mixture is needed.

**Rule.** New behaviour comes from the model graph, which is learned, and the cycle, which is general. It does not
come from a new special-purpose reader per task. A "collection reader" or a "Boolean reader" in the old sense is a
symptom of drift. The graph-native form is a typed state plus transformations, addressed like everything else.
