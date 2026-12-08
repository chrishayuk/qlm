"""State and addressing: the working graph (``qlm-wgraph``).

- the working graph of a story prefix and its program: ``Graph``, ``Program``, ``LiftTable``; its signed
  log-linear decoder ``Decoder``;
- typed state on the graph (``Graph`` methods): ``add_node(kind, mode=, op=, by=)``, ``kind``, ``nodes_of``,
  exact attributes ``set_attr`` / ``attr`` / ``with_attr`` (values: bool, int, ``fractions.Fraction``,
  ``NodeRef``), typed edges ``add_edge`` / ``set_edge`` / ``remove_edges`` / ``edges`` / ``incoming``,
  ``provenance`` / ``set_provenance``, ``set_model_ref`` / ``model_ref``, ``set_state_budgets`` (required before
  any typed write; ``Graph.typed(max_nodes=, max_edges=)`` is an empty graph with them set), and the shared node
  identity ``node_ref`` / ``resolve`` (``NodeRef``). A refused write raises ``StateError`` (a ``ValueError``);
- the common addressing contract: ``Lift``, ``Same``, ``HasValue``, ``Follow``, ``Back`` (each
  ``address(graph, from_node) -> [(node, score)]``, highest first, ties by node id) and ``normalise``.

Counting a lift table from stories is estimation: ``qlm.learn.count_lift``.

    from qlm.graph import Graph, Same, Follow
    g = Graph.typed(max_nodes=100, max_edges=8)
    a = g.add_node("entity", mode="observed", op="name")
"""
from ._engine import (Back, Decoder, Follow, Graph, HasValue, Lift, LiftTable, NodeRef, Program, Same,  # noqa: F401
                      StateError, normalise)

__all__ = ["Graph", "Program", "LiftTable", "Decoder", "NodeRef", "StateError",
           "Lift", "Same", "HasValue", "Follow", "Back", "normalise"]
