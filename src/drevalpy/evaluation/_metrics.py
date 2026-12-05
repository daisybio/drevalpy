"""The evaluation metrics: what each one measures, its library function, and when its score is undefined.

:class:`Metric` is the one list of metrics. Each member is its own stored name, carries its
:class:`MetricKind` and calls one function of ``scipy.stats`` or ``sklearn.metrics``
(:class:`Library`); drevalpy owns no formula. It owns the **undefined-score rule**, written once
in :func:`score_pairs` and keyed on the kind, for pooled and per-group scores alike: ``NaN`` where
the data cannot support the score, ``0.0`` for a correlation of a constant prediction, otherwise
the library's score. The cases are tabled in :doc:`/reference/metrics`. The library is never
called on a group the rule decides, so it never warns about constant input.

A new metric is one new member (stored name, kind, :class:`LibraryFunction`) plus its hand-written
row in ``docs/reference/metrics.rst``; the CLI, plots and scoring read the enum. Saved results use
the member values, so existing values stay as they are.

``scipy.stats`` and ``sklearn.metrics`` are imported on the first call of a function: this module
is on the import path of ``import drevalpy`` (see ``tests/test_import_cost_policy.py``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Final, Literal, NoReturn, assert_never

if TYPE_CHECKING:
    import numpy as np

    from ._pairs import Pairs

#: ``R^2`` and the correlations are undefined below this many pairs.
MIN_GROUP_SIZE: Final[int] = 2


class MetricKind(Enum):
    """What a metric measures. The kind decides when the data supports a score and which way is better."""

    #: A prediction error: ``MSE``, ``RMSE``, ``MAE``. Lower is better; defined with one pair.
    ERROR = "error"
    #: The goodness of fit: ``R^2``. Higher is better; needs two pairs and a varying response.
    FIT = "fit"
    #: A correlation: ``Pearson``, ``Spearman``, ``Kendall``. As fit, and a constant prediction scores ``0.0``.
    CORRELATION = "correlation"


class Library(StrEnum):
    """The libraries a metric function comes from. Each one has its own calling convention."""

    #: Takes ``(y_pred, y_true)`` and returns a result whose ``statistic`` is the score. The
    #: correlations used (``pearsonr``, ``spearmanr``, ``kendalltau``) are symmetric in their two
    #: arguments, so the order does not change the score.
    SCIPY_STATS = "scipy.stats"
    #: Takes ``(y_true, y_pred)`` and returns the score.
    SKLEARN_METRICS = "sklearn.metrics"


@dataclass(frozen=True)
class LibraryFunction:
    """A function of one :class:`Library`, imported on its first call.

    It owns the calling conventions of the libraries, so no metric repeats them.
    """

    #: Library of the function.
    module: Library
    #: Name of the function in :attr:`module`.
    name: str

    def __call__(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Score one group's pairs.

        :param y_pred: Predictions.
        :param y_true: Observed responses.
        :returns: The library's score.
        """
        function = getattr(importlib.import_module(self.module), self.name)
        match self.module:
            case Library.SCIPY_STATS:
                return float(function(y_pred, y_true).statistic)
            case Library.SKLEARN_METRICS:
                return float(function(y_true, y_pred))
            case _:
                assert_never(self.module)


class Metric(StrEnum):
    """The evaluation metrics, in report order. Each member is its name: ``Metric.PEARSON == "Pearson"``.

    The names are case-sensitive and are the keys results are stored under. ``Metric(name)`` looks a
    name up and raises ``ValueError`` listing the names for an unknown one; iterate ``Metric`` for every
    metric. Score with :func:`drevalpy.evaluation.evaluate` or :func:`drevalpy.evaluation.evaluate_per_group`.
    """

    #: What the metric measures; decides its undefined scores and its :attr:`direction`.
    kind: MetricKind
    #: The library function, called only on pairs the rule leaves to it.
    function: LibraryFunction

    def __new__(cls, name: str, kind: MetricKind, function: LibraryFunction) -> Metric:
        """Create a member from its row below.

        :param name: The stored name.
        :param kind: What the metric measures.
        :param function: The library function.
        :returns: The member, equal to and hashing like ``name``.
        """
        member = str.__new__(cls, name)
        member._value_ = name
        member.kind = kind
        member.function = function
        return member

    MSE = "MSE", MetricKind.ERROR, LibraryFunction(Library.SKLEARN_METRICS, "mean_squared_error")
    RMSE = "RMSE", MetricKind.ERROR, LibraryFunction(Library.SKLEARN_METRICS, "root_mean_squared_error")
    MAE = "MAE", MetricKind.ERROR, LibraryFunction(Library.SKLEARN_METRICS, "mean_absolute_error")
    R2 = "R^2", MetricKind.FIT, LibraryFunction(Library.SKLEARN_METRICS, "r2_score")
    PEARSON = "Pearson", MetricKind.CORRELATION, LibraryFunction(Library.SCIPY_STATS, "pearsonr")
    SPEARMAN = "Spearman", MetricKind.CORRELATION, LibraryFunction(Library.SCIPY_STATS, "spearmanr")
    KENDALL = "Kendall", MetricKind.CORRELATION, LibraryFunction(Library.SCIPY_STATS, "kendalltau")

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown name with the list of known ones.

        :param value: The name that matched no member.
        :raises ValueError: Always.
        """
        raise ValueError(f"Unknown metric {value!r}. Available: {', '.join(cls)}")

    @property
    def direction(self) -> Literal["min", "max"]:
        """Whether lower or higher is better: ``"min"`` for an error, ``"max"`` for ``R^2`` and the correlations."""
        return "min" if self.kind is MetricKind.ERROR else "max"


def score_pairs(metric: Metric, pairs: Pairs) -> float:
    """Score one group under the undefined-score rule of the module docstring.

    :param metric: The metric.
    :param pairs: The pairs of one group.
    :returns: ``NaN`` where the data cannot support the score, ``0.0`` for a correlation of a
        constant prediction, otherwise the library function's score.
    """
    if len(pairs) == 0:
        return float("nan")
    if metric.kind is not MetricKind.ERROR:
        if len(pairs) < MIN_GROUP_SIZE or pairs.response_is_constant:
            return float("nan")
        if metric.kind is MetricKind.CORRELATION and pairs.prediction_is_constant:
            return 0.0
    return metric.function(pairs.y_pred, pairs.y_true)
