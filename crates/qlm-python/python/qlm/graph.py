"""State: the working graph (``qlm-wgraph``).

- the working graph of a story prefix: ``Graph``;
- typed state on the graph (``Graph`` methods): ``add_node(kind, mode=, op=, by=)``, ``kind``, ``nodes_of``,
  exact attributes ``set_attr`` / ``attr`` / ``with_attr`` (values: bool, int, ``fractions.Fraction``,
  ``NodeRef``), typed edges ``add_edge`` / ``set_edge`` / ``remove_edges`` / ``edges`` / ``incoming``,
  ``provenance`` / ``set_provenance``, ``set_model_ref`` / ``model_ref``, ``set_state_budgets`` (required before
  any typed write; ``Graph.typed(max_nodes=, max_edges=)`` is an empty graph with them set), and the shared node
  identity ``node_ref`` / ``resolve`` (``NodeRef``). A refused write raises ``StateError`` (a ``ValueError``);
- scoped regions (bounded lifetimes for temporary computation): ``open_region(max_nodes=, max_edges=)``,
  ``commit_region(keep) -> {old: new}`` (keeps ``keep`` and what they reach in the region; the rest is released),
  ``discard_region()``, ``open_regions()``. While a region is open only its own nodes can be written;
- dense node features (fixed-width float vectors on any node, tokens included; any producer may write them):
  ``declare_dense(name, width)``, ``set_dense(n, t, v)`` (needs ``max_dense_values`` in the budgets), ``dense``.

    from qlm.graph import Graph
    g = Graph.typed(max_nodes=100, max_edges=8)
    a = g.add_node("entity", mode="observed", op="name")
"""
from ._engine import Graph, NodeRef, StateError  # noqa: F401

__all__ = ["Graph", "NodeRef", "StateError"]
