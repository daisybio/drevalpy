"""The warning that featurizers and predictors share when too many of their inputs are unusable.

A :class:`~drevalpy.components.featurizers.featurizer.Featurizer` (per entity) and a
:class:`~drevalpy.components.predictors.abstract.base.Predictor` (per pair) each declare a
``nan_threshold`` class attribute: the share of unusable inputs above which a fit warns.
:func:`warn_if_above_nan_threshold` is the one place that decides and words that warning.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

_logger = logging.getLogger(__name__)


class _HasNanThreshold(Protocol):
    """A component that declares the share of unusable inputs it tolerates without a warning."""

    nan_threshold: float


def warn_if_above_nan_threshold(owner: _HasNanThreshold, valid: np.ndarray, step: str) -> None:
    """Log a warning when the share of unusable inputs exceeds ``owner.nan_threshold``.

    :param owner: The featurizer or predictor whose inputs *valid* describes; its class name and
        ``nan_threshold`` appear in the message.
    :param valid: Boolean array, ``True`` for a usable input; an empty array never warns.
    :param step: The step that checked the inputs, such as ``"fit"``.
    """
    if len(valid) == 0:
        return
    invalid_share = 1.0 - valid.mean()
    if invalid_share > owner.nan_threshold:
        _logger.warning(
            "%s.%s: %.0f%% of inputs are invalid (threshold: %.0f%%)",
            type(owner).__name__,
            step,
            invalid_share * 100,
            owner.nan_threshold * 100,
        )
