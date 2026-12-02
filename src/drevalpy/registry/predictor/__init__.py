"""Predictor registry: the ``register`` decorator and the registry of predictor classes."""

from ._registry import predictor_registry, register

__all__ = ["predictor_registry", "register"]
