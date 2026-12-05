"""Curve-quality filtering for the response matrix.

Published screens ship every CurveCurator fit, including curves whose fit is meaningless.
:class:`CurveQuality` defines thresholds on the companion quality layers (defaulting to
``relevance_score >= -log10(ALPHA)`` and ``abs(fold_change) >= FC_LIM``, matching CurveCurator's
``regulation != 0``). A ``None`` threshold disables that check; :meth:`CurveQuality.off`
disables all checks and needs no quality layers.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import Field, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from drevalpy.types.enums import Regulation

if TYPE_CHECKING:
    from drevalpy.types.data.dataset import Dataset

_Comparison = Callable[[np.ndarray, float], np.ndarray]
_Transform = Callable[[np.ndarray], np.ndarray] | None

#: CurveCurator's significance level, the ``alpha`` of its F-statistic config.
ALPHA: Final = 0.05
#: CurveCurator's fold-change limit, the ``fc_lim`` of its F-statistic config.
FC_LIM: Final = 0.45

_REGULATION_LAYER: Final = "regulation"


def _threshold(
    layer: str, comparison: _Comparison, transform: _Transform = None, *, default: float | None = None
) -> Any:
    """Declare a threshold field: its value is compared with a quality layer, ``None`` disables it.

    :param layer: Response layer holding the metric.
    :param comparison: The comparison a passing value satisfies, called as ``comparison(values, threshold)``.
    :param transform: Applied to the layer before the comparison, such as ``np.abs``.
    :param default: The default threshold.
    :returns: A dataclass field whose metadata holds the rule.
    """
    return field(default=default, metadata={"rule": (layer, comparison, transform)})


@dataclass(frozen=True)
class CurveQuality:
    """Thresholds a pair's fitted curve must meet to be kept.

    Defaults match CurveCurator's ``alpha = 0.05`` (``relevance_score >= -log10(0.05)``) and
    ``fc_lim = 0.45`` (``abs(fold_change) >= 0.45``). Unset (``None``) thresholds are ignored,
    and NaN metric values always fail. Use :meth:`off` to keep every finite response without
    reading quality layers. Every field with a ``"rule"`` in its metadata is a threshold; the rule names the
    layer it reads and how a value passes.
    """

    min_relevance_score: float | None = _threshold("relevance_score", operator.ge, default=-math.log10(ALPHA))
    min_abs_fold_change: float | None = _threshold("fold_change", operator.ge, np.abs, default=FC_LIM)
    max_p_value: float | None = _threshold("p_value", operator.le)
    min_log_p_value: float | None = _threshold("log_p_value", operator.ge)
    min_f_value: float | None = _threshold("f_value", operator.ge)
    min_f_value_sam: float | None = _threshold("f_value_sam", operator.ge)
    min_r2: float | None = _threshold("R2", operator.ge)
    max_rmse: float | None = _threshold("RMSE", operator.le)
    min_signal_quality: float | None = _threshold("signal_quality", operator.ge)
    min_abs_slope: float | None = _threshold("slope", operator.ge, np.abs)
    max_abs_slope: float | None = _threshold("slope", operator.le, np.abs)
    min_front: float | None = _threshold("front", operator.ge)
    max_back: float | None = _threshold("back", operator.le)
    min_pec50: float | None = _threshold("pEC50", operator.ge)
    max_pec50: float | None = _threshold("pEC50", operator.le)
    regulation: tuple[Regulation, ...] | None = None

    def __post_init__(self) -> None:
        """Store *regulation* as a sorted, deduplicated tuple of :class:`~drevalpy.types.enums.Regulation`.

        A label that is not a ``Regulation`` raises ``ValueError`` listing the valid ones.
        """
        if self.regulation is not None:
            labels = [self.regulation] if isinstance(self.regulation, str) else self.regulation
            object.__setattr__(self, "regulation", tuple(sorted({Regulation(label) for label in labels})))

    @classmethod
    def off(cls) -> CurveQuality:
        """Disable all quality checks; keep every finite response in the dataset's measure."""
        return cls(**{f.name: None for f in fields(cls) if "rule" in f.metadata})

    def _active(self) -> list[tuple[Field, float]]:
        """Return the threshold fields that are set, with their values."""
        thresholds = [(f, getattr(self, f.name)) for f in fields(self) if "rule" in f.metadata]
        return [(f, value) for f, value in thresholds if value is not None]

    def mask(self, dataset: Dataset) -> np.ndarray:
        """Return a boolean ``(n_samples, n_drugs)`` mask of pairs passing every active check.

        It does not look at the response the models train on: whether that is finite is
        :func:`~drevalpy.data.splitters.observed_mask`'s check. With no active check (:meth:`off`)
        every pair passes and no layer is read. Missing layers raise ``KeyError`` (via
        ``dataset.get_response_layer``).

        :param dataset: Dataset whose response layers hold the curve-quality metrics.
        :returns: Boolean mask, True where the curve passes.
        """
        passed = np.ones(dataset.response_matrix.shape, dtype=bool)
        for threshold_field, threshold in self._active():
            layer, comparison, transform = threshold_field.metadata["rule"]
            values = np.asarray(dataset.get_response_layer(layer), dtype=np.float64)
            if transform is not None:
                values = transform(values)
            passed &= comparison(values, threshold) & ~np.isnan(values)
        if self.regulation is not None:
            from drevalpy.curation._metrics import REGULATION_ENCODING

            codes = np.asarray(dataset.get_response_layer(_REGULATION_LAYER), dtype=np.float64)
            wanted = [REGULATION_ENCODING[label] for label in self.regulation]
            passed &= np.isin(codes, wanted)
        return passed

    def to_metadata(self) -> dict[str, Any]:
        """Return the active checks as a JSON-safe dict (empty for :meth:`off`).

        :returns: Active threshold values, plus ``regulation`` when set.
        """
        metadata: dict[str, Any] = {f.name: float(value) for f, value in self._active()}
        if self.regulation is not None:
            metadata["regulation"] = [label.value for label in self.regulation]
        return metadata
