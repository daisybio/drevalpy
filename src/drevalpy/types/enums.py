"""Closed sets of choices: errors, accelerator, early stopping, scope, prediction, randomization, join, regulation."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import NoReturn


class OnError(StrEnum):
    """What to do when a run raises an exception."""

    RECORD = "record"
    """Log a warning and store a ``RunFailure`` on the result, then continue with other runs."""

    RAISE = "raise"
    """Stop at the first error and re-raise it."""


class Accelerator(StrEnum):
    """Whether a component runs on a torch accelerator, ordered from weakest to strongest.

    ``NONE`` runs on the CPU only. ``OPTIONAL`` uses an accelerator when torch finds one and
    falls back to the CPU otherwise. ``REQUIRED`` cannot run without one.
    """

    NONE = "none"
    OPTIONAL = "optional"
    REQUIRED = "required"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown level with the list of known ones.

        :param value: The name that matched no member.
        :raises ValueError: Always.
        """
        raise ValueError(f"Unknown accelerator {value!r}. Available: {', '.join(cls)}")

    @classmethod
    def strongest(cls, levels: Iterable[Accelerator]) -> Accelerator:
        """Return the strongest of *levels*, or ``NONE`` when there are none.

        :param levels: The levels of the components of a model.
        :returns: ``REQUIRED`` if any level is required, else ``OPTIONAL`` if any is optional, else ``NONE``.
        """
        order = list(cls)
        return max(levels, key=order.index, default=cls.NONE)


class EarlyStopping(StrEnum):
    """Whether a model stops training early on a holdout of its training pairs."""

    NONE = "none"
    """The model trains for a fixed budget."""

    OPTIONAL = "optional"
    """The model stops early when it is given a holdout, and runs without one."""

    REQUIRED = "required"
    """The model cannot run without a holdout."""


class ModelScope(StrEnum):
    """Whether a model fits one model on the pairs of all drugs (multi-drug) or one per drug (single-drug)."""

    MULTI_DRUG = "multi_drug"
    SINGLE_DRUG = "single_drug"


class PredictionMode(StrEnum):
    """Whether the model predicts a continuous response or a discrete class."""

    REGRESSION = "regression"
    CLASSIFICATION = "classification"


class RandomizationType(StrEnum):
    """How a randomization test randomizes what the featurizers of a view output."""

    PERMUTATION = "permutation"
    """Shuffle the rows, so each sample or drug gets another one's values."""

    INVARIANT = "invariant"
    """Draw new values that keep each row's mean and standard deviation (and a graph's degrees)."""


class RandomizationMode(StrEnum):
    """Which view a randomization test randomizes: sample or drug, one view (``R``) or its complement (``C``)."""

    SVRC = "SVRC"
    SVCC = "SVCC"
    SVRD = "SVRD"
    SVCD = "SVCD"


class Join(StrEnum):
    """How :func:`drevalpy.data.concat` combines views that disagree on feature names."""

    EXACT = "exact"
    """Every input carries the same feature names in each view they share."""

    INNER = "inner"
    """Keep only the feature names common to all inputs."""


class Regulation(StrEnum):
    """CurveCurator's verdict on whether a drug regulates a pair's response; the labels of the ``regulation`` layer."""

    UP = "up"
    DOWN = "down"
    NOT = "not"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown label with the list of known ones.

        :param value: The label that matched no member.
        :raises ValueError: Always.
        """
        raise ValueError(f"Unknown regulation label {value!r}. Valid: {', '.join(cls)}")
