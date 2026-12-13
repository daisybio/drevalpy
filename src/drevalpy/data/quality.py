"""Curve-quality filtering for the response matrix.

Published screens ship every CurveCurator fit, including curves whose fit is meaningless.
:class:`CurveQuality` defines thresholds on the companion quality layers (defaulting to
``relevance_score >= -log10(ALPHA)`` and ``abs(fold_change) >= FC_LIM``, matching CurveCurator's
``regulation != 0``). A ``None`` threshold disables that check; :meth:`CurveQuality.off`
disables all checks and needs no quality layers.

**Range checks.** Two thresholds judge the value of the measure itself rather than the fit: an IC50 more
than :data:`IC50_RANGE_FACTOR` times outside the pair's tested range (``min_concentration`` to
``max_concentration``) and an EC50 outside that range are invalid, the exclusion criteria of the
DrEval publication (Bernett et al., Nat. Commun. 2026). Each applies only while the dataset's measure is
that concentration (:data:`_MEASURE_CONCENTRATIONS`): the publication set an invalid IC50 to NaN in
``LN_IC50`` only, and an invalid EC50 in ``pEC50`` only, so training on ``LN_IC50`` keeps a pair whose
EC50 lies outside the range, and ``AUC`` gets neither check. These are the only checks that follow the
measure; every other threshold reads its own layer whatever the measure is.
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

#: How many times below the lowest or above the highest tested concentration an IC50 may lie.
IC50_RANGE_FACTOR: Final = 10.0

_REGULATION_LAYER: Final = "regulation"
_RANGE_LAYERS: Final = ("min_concentration", "max_concentration")

#: The measures a range check applies to: the concentration each one is, and how to read it in µM.
_MEASURE_CONCENTRATIONS: Final[dict[str, tuple[str, _Transform]]] = {
    "IC50": ("IC50", None),
    "LN_IC50": ("IC50", np.exp),
    "EC50": ("EC50", None),
    "pEC50": ("EC50", lambda pec50: np.power(10.0, 6.0 - pec50)),
}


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


def _range_threshold(concentration: str, *, default: float) -> Any:
    """Declare a range check: the factor by which *concentration* may lie outside the tested range.

    :param concentration: ``"IC50"`` or ``"EC50"``, a concentration of :data:`_MEASURE_CONCENTRATIONS`.
    :param default: The default factor; 1 keeps only values inside the range.
    :returns: A dataclass field whose metadata names the concentration it checks.
    """
    return field(default=default, metadata={"range": concentration})


def _is_threshold(threshold_field: Field) -> bool:
    """Whether a field of :class:`CurveQuality` is a threshold, that is a layer or a range check."""
    return "rule" in threshold_field.metadata or "range" in threshold_field.metadata


@dataclass(frozen=True)
class CurveQuality:
    """Thresholds a pair's fitted curve must meet to be kept.

    Defaults match CurveCurator's ``alpha = 0.05`` (``relevance_score >= -log10(0.05)``) and
    ``fc_lim = 0.45`` (``abs(fold_change) >= 0.45``), plus the range checks of the module docstring:
    an IC50 within a factor of :data:`IC50_RANGE_FACTOR` of the tested range when the measure is
    ``IC50`` or ``LN_IC50``, an EC50 within the range when it is ``EC50`` or ``pEC50``. Unset (``None``)
    thresholds are ignored, and NaN metric values always fail. Use :meth:`off` to keep every finite
    response without reading quality layers. Every field with a ``"rule"`` in its metadata is a threshold
    on a layer, the rule naming the layer and how a value passes; every field with a ``"range"`` is a range
    check, naming the concentration it checks.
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
    max_ic50_range_factor: float | None = _range_threshold("IC50", default=IC50_RANGE_FACTOR)
    max_ec50_range_factor: float | None = _range_threshold("EC50", default=1.0)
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
        return cls(**{f.name: None for f in fields(cls) if _is_threshold(f)})

    def _active(self) -> list[tuple[Field, float]]:
        """Return the threshold fields that are set, with their values."""
        thresholds = [(f, getattr(self, f.name)) for f in fields(self) if _is_threshold(f)]
        return [(f, value) for f, value in thresholds if value is not None]

    def mask(self, dataset: Dataset) -> np.ndarray:
        """Return a boolean ``(n_samples, n_drugs)`` mask of pairs passing every active check.

        Only the range checks read the response the models train on, and only when its measure is the
        concentration they check; whether it is finite is :func:`~drevalpy.data.splitters.observed_mask`'s
        check. With no active check (:meth:`off`) every pair passes and no layer is read. Missing layers
        raise ``KeyError`` (via ``dataset.get_response_layer``).

        :param dataset: Dataset whose response layers hold the curve-quality metrics.
        :returns: Boolean mask, True where the curve passes.
        """
        passed = np.ones(dataset.response_matrix.shape, dtype=bool)
        concentration, to_um = _MEASURE_CONCENTRATIONS.get(dataset.measure, (None, None))
        for threshold_field, threshold in self._active():
            if "range" in threshold_field.metadata:
                if threshold_field.metadata["range"] == concentration:
                    passed &= _in_range(dataset, to_um, threshold)
                continue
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


def _in_range(dataset: Dataset, to_um: _Transform, factor: float) -> np.ndarray:
    """Return where the measure, in µM, lies within *factor* of each pair's tested range.

    :param dataset: Dataset whose measure is a concentration of :data:`_MEASURE_CONCENTRATIONS`.
    :param to_um: Reads the measure as a concentration in µM; ``None`` when it already is one.
    :param factor: How many times below the lowest or above the highest tested concentration the value may lie.
    :returns: Boolean mask; False where the value or the range is NaN.
    """
    values = np.asarray(dataset.response_matrix, dtype=np.float64)
    if to_um is not None:
        values = to_um(values)
    low, high = (np.asarray(dataset.get_response_layer(name), dtype=np.float64) for name in _RANGE_LAYERS)
    return (values >= low / factor) & (values <= high * factor)
