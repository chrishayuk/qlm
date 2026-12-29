"""State: what a composed session's working graph holds.

``ComposedSession.graph()`` gives a ``Graph``: a read-only copy of the graph now. The model writes its state in Rust
alone, so Python makes no graph and changes none; the session's edit requests (``qlm.observe``) are the interventions.

- ``kind``, ``nodes_of(kind)``, ``provenance``, ``model_ref``, ``surface``, ``token``, ``current``;
- exact attributes ``attr`` / ``with_attr`` (values: bool, int, ``fractions.Fraction``, ``NodeRef``);
- typed edges ``edges`` / ``incoming``, dense features ``dense``;
- the shared node identity ``node_ref`` / ``resolve`` (``NodeRef``).
"""
from ._engine import Graph, NodeRef  # noqa: F401

__all__ = ["Graph", "NodeRef"]
