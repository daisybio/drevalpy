"""The AUC over a range every input measured, for :func:`drevalpy.data.concat`.

Studies test a drug over different concentration ranges, so their own ``AUC`` layers are not
comparable. The shared AUC integrates every curve over one range per drug: the part of the
concentration axis that every input that has the drug actually tested.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.types.data.dataset._anndata import to_dense
from drevalpy.types.data.views import X_MEASURE_KEY

from . import _logistic

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

logger = logging.getLogger(__name__)

#: Name of the stacked layer and of the two ``var`` columns holding its bounds (µM).
LAYER = "AUC_shared"
LOW_COLUMN = "auc_shared_low"
HIGH_COLUMN = "auc_shared_high"

_PARAMETERS = ("pEC50", "slope", "front", "back")
_RANGE_LAYERS = ("min_concentration", "max_concentration")


def _has(adata: ad.AnnData, name: str) -> bool:
    """Whether *name* is a layer of *adata* or the measure its ``X`` holds."""
    return name in adata.layers or name == adata.uns.get(X_MEASURE_KEY)


def _matrix(adata: ad.AnnData, name: str) -> np.ndarray:
    """Dense float64 matrix of the curve metric *name*, read from ``X`` when ``uns["x_column"]`` names it."""
    source = adata.X if name == adata.uns.get(X_MEASURE_KEY) else adata.layers[name]
    return np.asarray(to_dense(source), dtype=np.float64)


def _missing(responses: Sequence[ad.AnnData], names: Sequence[str]) -> dict[str, list[str]]:
    """Return the curve metrics each input lacks, by input name; inputs that lack none are left out."""
    needed = (*_PARAMETERS, *_RANGE_LAYERS)
    lacking = {
        name: [layer for layer in needed if not _has(adata, layer)]
        for adata, name in zip(responses, names, strict=True)
    }
    return {name: layers for name, layers in lacking.items() if layers}


def _column_medians(values: np.ndarray) -> np.ndarray:
    """Median of the finite, positive entries of each column; NaN for a column without any."""
    valid = np.where(np.isfinite(values) & (values > 0), values, np.nan)
    medians = np.full(values.shape[1], np.nan)
    has_value = ~np.isnan(valid).all(axis=0)
    medians[has_value] = np.nanmedian(valid[:, has_value], axis=0)
    return medians


def shared_ranges(responses: Sequence[ad.AnnData]) -> pd.DataFrame:
    """Return the concentration range per drug that every input with the drug tested.

    Per input, a drug's lowest and highest tested concentration are the medians of the finite
    ``min_concentration`` and ``max_concentration`` of its curves. Over inputs, the lower bound is
    the largest of the minima and the upper bound the smallest of the maxima; a drug of one input
    gets that input's medians. The bounds of a drug that no input has a finite range for are NaN,
    and ``low >= high`` (no common range) is kept as it is.

    :param responses: The response of each input, with the layers ``min_concentration`` and
        ``max_concentration`` in µM.
    :returns: A frame over the union of the drug IDs in first-seen order, with the columns
        ``auc_shared_low`` and ``auc_shared_high`` in µM.
    """
    import pandas as pd

    drugs = pd.Index(dict.fromkeys(drug for adata in responses for drug in adata.var_names))
    lows = np.full((len(responses), len(drugs)), np.nan)
    highs = np.full_like(lows, np.nan)
    for row, adata in enumerate(responses):
        columns = drugs.get_indexer(adata.var_names)
        lows[row, columns] = _column_medians(_matrix(adata, "min_concentration"))
        highs[row, columns] = _column_medians(_matrix(adata, "max_concentration"))
    low, high = np.fmax.reduce(lows, axis=0), np.fmin.reduce(highs, axis=0)
    return pd.DataFrame({LOW_COLUMN: low, HIGH_COLUMN: high}, index=drugs)


def add_shared_auc(stacked: ad.AnnData, responses: Sequence[ad.AnnData], names: Sequence[str]) -> None:
    """Add the ``AUC_shared`` layer and its ``var`` bounds to a stacked response, in place.

    Each curve's AUC is :func:`drevalpy.data._logistic.auc` over the bounds of its drug (see
    :func:`shared_ranges`), NaN where the drug has no common range or the curve has a NaN parameter.
    If an input lacks one of ``pEC50`` (in ``X`` or a layer), ``slope``, ``front``, ``back``,
    ``min_concentration`` or ``max_concentration``, nothing is added and one warning names them.

    :param stacked: The result of stacking *responses*.
    :param responses: The response of each input.
    :param names: Dataset name of each input, for the warning.
    """
    lacking = _missing(responses, names)
    if lacking:
        detail = "; ".join(f"{name}: {', '.join(layers)}" for name, layers in lacking.items())
        logger.warning("concat did not compute %s, curve metrics missing in %s", LAYER, detail)
        return
    ranges = shared_ranges(responses).reindex(stacked.var_names)
    low = np.broadcast_to(ranges[LOW_COLUMN].to_numpy(), stacked.shape)
    high = np.broadcast_to(ranges[HIGH_COLUMN].to_numpy(), stacked.shape)
    params = _logistic.CurveParams(*(_matrix(stacked, name).ravel() for name in _PARAMETERS))
    area = _logistic.auc(params, low.ravel(), high.ravel()).reshape(stacked.shape)
    stacked.layers[LAYER] = area.astype(np.float32)
    stacked.var[LOW_COLUMN] = ranges[LOW_COLUMN].to_numpy()
    stacked.var[HIGH_COLUMN] = ranges[HIGH_COLUMN].to_numpy()
