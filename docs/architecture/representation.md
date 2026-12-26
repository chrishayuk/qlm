# Representation

Representation is what something means: the vectors, classes and roles that addressing compares and the readout
reads. All are learned without neural networks ([learning.md](learning.md)).

| representation | learned by | where | used by |
|---|---|---|---|
| word embeddings | co-occurrence counts → PPMI → SVD | Rust fit::embed (historical reference in v6/embed.py) | bilinear addressing, reads, the readout, slot classes |
| word classes | k-means over embeddings | historical research output, Rust acquisition required before reuse | lift features (`c`), slot classes |
| contextual roles | HMM fitted by Baum-Welch; the forward posterior per occurrence | `qlm_block::hmm`, `role` | addressing and read features |
| value representations | value tables (H2x, H2xL) | fitted outside the engine (historical); story read | what a read returns |
| exact values | `qlm_alu::Value` | `qlm-alu` | quantities, results, capabilities |

**Rules**
- A representation belongs to the model graph and is immutable at inference.
- Representations of working-graph objects (entities, results) are derived from model-graph representations. A result
  is represented by its value token's representation, for example.
- No neural embeddings and no transformer-derived features ([principles.md](principles.md) §3).
