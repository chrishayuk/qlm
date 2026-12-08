"""Observability: metrics, watchable run directories and file identity.

- ``Metrics`` and ``Run`` (a run directory that ``python/bin/qlm_watch.py`` follows);
- ``file_sha256`` (the identity checkpoints and dependency manifests record).

Traces are the mechanisms' own: ``qlm.graph.Graph.take_trace`` (working-graph passes), ``qlm.block.explain``
(one prediction's account) and the composed session's ``trace`` (each value the numeric read emitted).
"""
from ._engine import Metrics, Run, file_sha256  # noqa: F401

__all__ = ["Metrics", "Run", "file_sha256"]
