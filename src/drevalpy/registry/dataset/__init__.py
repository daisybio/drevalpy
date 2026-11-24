"""Dataset registry: the built-in and user-registered dataset sources and entries.

Reach it through :data:`dataset_registry`: ``register_source`` adds a source and ``register``
adds a dataset under one.
"""

from __future__ import annotations

from ._registry import dataset_registry

__all__ = ["dataset_registry"]
