"""State and addressing: the working graph (``qlm-wgraph``).

- the working graph of a story prefix and its program: ``Graph``, ``Program``, ``LiftTable``; its signed
  log-linear decoder ``Decoder``;
- typed state on the graph (``Graph`` methods): ``add_node(kind, mode=, op=, by=)``, ``kind``, ``nodes_of``,
  exact attributes ``set_attr`` / ``attr`` / ``with_attr`` (values: bool, int, ``fractions.Fraction``,
  ``NodeRef``), typed edges ``add_edge`` / ``set_edge`` / ``remove_edges`` / ``edges`` / ``incoming``,
  ``provenance`` / ``set_provenance``, ``set_model_ref`` / ``model_ref``, ``set_state_budgets`` (required before
  any typed write; ``Graph.typed(max_nodes=, max_edges=)`` is an empty graph with them set), and the shared node
  identity ``node_ref`` / ``resolve`` (``NodeRef``). A refused write raises ``StateError`` (a ``ValueError``);
- scoped regions (bounded lifetimes for temporary computation): ``open_region(max_nodes=, max_edges=)``,
  ``commit_region(keep) -> {old: new}`` (keeps ``keep`` and what they reach in the region; the rest is released),
  ``discard_region()``, ``open_regions()``. While a region is open only its own nodes can be written;
- statistical features on typed nodes: ``set_features(n, t, {value: weight})``, addressed by ``LiftTyped``
  (never read by token prediction);
- the common addressing contract: ``Lift``, ``LiftTyped``, ``Same``, ``HasValue``, ``Follow``, ``Back`` (each
  ``address(graph, from_node) -> [(node, score)]``, highest first, ties by node id) and ``normalise``;
- dense node features (fixed-width float vectors on any node, tokens included; any producer may write them):
  ``declare_dense(name, width)``, ``set_dense(n, t, v)`` (needs ``max_dense_values`` in the budgets), ``dense``,
  bilinear addressing ``address_dense(from_node, q, k, Q, K, bias_attr=None, beta=None, causal=False)``, the weighted
  read ``read_dense([(node, weight)], t)``, and transformation ``apply_matrix(M, v)`` (``v · M``) with the write-back
  ``set_dense_transformed(n, out, M, x)``. Nothing here learns the matrices;
- the general transformation over several inputs ``Combination(inputs, width, linear=[(i, A)], products=[((i, A),
  (j, B), C)], constant=, to_distribution=)`` with ``apply(vectors)`` (a sparse vector is ``{index: value}``), and
  ``Graph.write_combined(kind, c, [(node, type)], out, mode=, op=)``, which writes the result with edges to its
  sources. A recurrent step takes its previous output as an input.

Counting a lift table from stories is estimation: ``qlm.learn.count_lift``.

    from qlm.graph import Graph, Same, Follow
    g = Graph.typed(max_nodes=100, max_edges=8)
    a = g.add_node("entity", mode="observed", op="name")
"""
from ._engine import (Back, Combination, Decoder, Follow, Graph, HasValue, Lift, LiftTable, LiftTyped, NodeRef, Program,  # noqa: F401
                      Same, StateError, apply_matrix, normalise)

__all__ = ["Graph", "Program", "LiftTable", "Decoder", "NodeRef", "StateError",
           "Lift", "LiftTyped", "Same", "HasValue", "Follow", "Back", "normalise", "apply_matrix", "Combination"]
