"""The AUC of every curve over one concentration range per drug, within a dataset and across datasets.

Studies, and the screens within one study, test a drug over different concentration ranges, so the
``AUC`` layer, which integrates each curve over its own tested range, is not comparable between
curves of one drug. This module integrates every curve of a drug over the same range instead:

* :func:`add_harmonized_auc` adds ``AUC_harmonized`` to one dataset's response, over the median of its
  drug's curves' ``min_concentration`` to the median of their ``max_concentration``;
* :func:`add_shared_auc` adds ``AUC_shared`` to the stacked response of :func:`drevalpy.data.concat`,
  over the part of the axis every input with the drug tested: the largest of the inputs' median minima
  to the smallest of their median maxima.

Both integrate the fitted four-parameter logistic (:func:`drevalpy.data._logistic.auc`) and give the
delta-method standard error of that area from the parameter covariances
(:func:`drevalpy.data._logistic.auc_error`), so the two rules share one integral and one error formula.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.errors import InvalidInputError
from drevalpy.types.data.dataset._anndata import to_dense
from drevalpy.types.data.views import X_MEASURE_KEY

from . import _logistic
from ._replicate_fits import KEY as REPLICATE_FITS_KEY

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

logger = logging.getLogger(__name__)

#: The within-dataset AUC layer, its error layer, and the two ``var`` columns holding its bounds (µM).
HARMONIZED_LAYER = "AUC_harmonized"
HARMONIZED_ERROR_LAYER = "AUC_harmonized_error"
HARMONIZED_LOW = "auc_harmonized_low"
HARMONIZED_HIGH = "auc_harmonized_high"

#: The cross-dataset AUC layer of :func:`drevalpy.data.concat`, its error layer, and its ``var`` bounds (µM).
SHARED_LAYER = "AUC_shared"
SHARED_ERROR_LAYER = "AUC_shared_error"
SHARED_LOW = "auc_shared_low"
SHARED_HIGH = "auc_shared_high"

#: Columns of :func:`drug_ranges`.
LOW, HIGH = "low", "high"

#: The parameter layers in :data:`drevalpy.data._logistic.PARAMETER_ORDER`, their standard errors, and the
#: off-diagonal covariances by parameter pair.
PARAMETERS = ("pEC50", "slope", "front", "back")
ERRORS = tuple(f"{name}_error" for name in _logistic.PARAMETER_ORDER)
COVARIANCES = {
    (first, second): f"cov_{first}_{second}"
    for index, first in enumerate(_logistic.PARAMETER_ORDER)
    for second in _logistic.PARAMETER_ORDER[index + 1 :]
}
RANGES = ("min_concentration", "max_concentration")

#: The table column the harmonized columns of ``replicate_fits`` follow, when the table has it.
_TABLE_ANCHOR = "auc_error"
_DRUG_COLUMN = "pubchem_id"

_Values = Callable[[str], np.ndarray]


def _has(adata: ad.AnnData, name: str) -> bool:
    """Whether *name* is a layer of *adata* or the measure its ``X`` holds."""
    return name in adata.layers or name == adata.uns.get(X_MEASURE_KEY)


def _matrix(adata: ad.AnnData, name: str) -> np.ndarray:
    """Dense float64 matrix of the curve metric *name*, read from ``X`` when ``uns["x_column"]`` names it."""
    source = adata.X if name == adata.uns.get(X_MEASURE_KEY) else adata.layers[name]
    return np.asarray(to_dense(source), dtype=np.float64)


def _missing(responses: Sequence[ad.AnnData], names: Sequence[str], needed: Sequence[str]) -> dict[str, list[str]]:
    """Return the curve metrics of *needed* each input lacks, by input name; inputs that lack none are left out."""
    lacking = {
        name: [layer for layer in needed if not _has(adata, layer)]
        for adata, name in zip(responses, names, strict=True)
    }
    return {name: layers for name, layers in lacking.items() if layers}


def _describe(lacking: dict[str, list[str]]) -> str:
    """``"<input>: <metric>, <metric>; ..."`` for a message."""
    return "; ".join(f"{name}: {', '.join(layers)}" for name, layers in lacking.items())


def _column_medians(values: np.ndarray) -> np.ndarray:
    """Median of the finite, positive entries of each column; NaN for a column without any."""
    valid = np.where(np.isfinite(values) & (values > 0), values, np.nan)
    medians = np.full(values.shape[1], np.nan)
    has_value = ~np.isnan(valid).all(axis=0)
    medians[has_value] = np.nanmedian(valid[:, has_value], axis=0)
    return medians


def drug_ranges(responses: Sequence[ad.AnnData]) -> pd.DataFrame:
    """Return the concentration range per drug that every input with the drug tested.

    Per input, a drug's lowest and highest tested concentration are the medians of the finite, positive
    ``min_concentration`` and ``max_concentration`` of its curves. Over inputs, the lower bound is the
    largest of the minima and the upper bound the smallest of the maxima; with one input, or for a drug of
    one input, these are that input's medians. The bounds of a drug that no input has a finite range for
    are NaN, and ``low >= high`` (no common range) is kept as it is.

    :param responses: The response of each input, with the layers ``min_concentration`` and
        ``max_concentration`` in µM.
    :returns: A frame over the union of the drug IDs in first-seen order, with the columns ``low`` and
        ``high`` in µM.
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
    return pd.DataFrame({LOW: low, HIGH: high}, index=drugs)


def _area(
    values: _Values, low: np.ndarray, high: np.ndarray, *, with_error: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """AUC (and its standard error) of the curves *values* reads, over ``[low, high]`` per curve.

    Only curves with finite parameters and bounds are integrated, so the covariance matrices are built for
    the measured curves alone; the others are NaN.
    """
    params = [values(name) for name in PARAMETERS]
    usable = np.isfinite(low) & np.isfinite(high) & np.logical_and.reduce([np.isfinite(item) for item in params])
    area = np.full(len(low), np.nan)
    error = np.full(len(low), np.nan) if with_error else None
    if not usable.any():
        return area, error
    curves = _logistic.CurveParams(*(item[usable] for item in params))
    area[usable] = _logistic.auc(curves, low[usable], high[usable])
    if error is not None:
        cov = _logistic.covariance(
            _logistic.CurveParams(*(values(name)[usable] for name in ERRORS)),
            {pair: values(name)[usable] for pair, name in COVARIANCES.items()},
        )
        error[usable] = _logistic.auc_error(curves, cov, low[usable], high[usable])
    return area, error


def range_auc(
    response: ad.AnnData, low: np.ndarray, high: np.ndarray, *, with_error: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrate every curve of *response* over the bounds of its drug.

    :param response: A response with the parameter layers ``pEC50`` (or ``X`` holding it), ``slope``,
        ``front`` and ``back``, and for the error their ``*_error`` and ``cov_*`` layers.
    :param low: Lower bound per drug (column), in µM.
    :param high: Upper bound per drug, in µM.
    :param with_error: Whether to compute the standard error as well.
    :returns: The float32 AUC matrix and, with *with_error*, its standard error (else ``None``); NaN where
        the drug has no range (``low >= high`` or a NaN bound) or a curve input is NaN.
    """
    shape = response.shape
    lows = np.broadcast_to(np.asarray(low, dtype=np.float64), shape).ravel()
    highs = np.broadcast_to(np.asarray(high, dtype=np.float64), shape).ravel()
    area, error = _area(lambda name: _matrix(response, name).ravel(), lows, highs, with_error=with_error)
    return area.reshape(shape).astype(np.float32), None if error is None else error.reshape(shape).astype(np.float32)


def table_range_auc(
    table: pd.DataFrame, low: pd.Series, high: pd.Series, *, with_error: bool = True
) -> tuple[np.ndarray, np.ndarray | None]:
    """Integrate the curve of every row of a replicate-fits table over the bounds of its drug.

    :param table: A ``replicate_fits`` table with the ``pubchem_id`` column and the parameter columns
        (``pEC50``, ``slope``, ``front``, ``back``), and for the error their ``*_error`` and ``cov_*`` columns.
    :param low: Lower bound in µM, indexed by drug ID.
    :param high: Upper bound in µM, indexed by drug ID.
    :param with_error: Whether to compute the standard error as well.
    :returns: The float32 AUC per row and, with *with_error*, its standard error (else ``None``); NaN for a
        row whose drug has no range, is not in *low*, or whose curve is not fitted.
    """
    import pandas as pd

    drugs = pd.Index(table[_DRUG_COLUMN].astype(str).to_numpy())
    index = pd.Index(low.index.astype(str))
    position = index.get_indexer(drugs)
    known = position >= 0
    lows = np.where(known, low.to_numpy(dtype=np.float64)[position], np.nan)
    highs = np.where(known, high.to_numpy(dtype=np.float64)[position], np.nan)
    area, error = _area(lambda name: table[name].to_numpy(dtype=np.float64), lows, highs, with_error=with_error)
    return area.astype(np.float32), None if error is None else error.astype(np.float32)


def _set_table_columns(table: pd.DataFrame, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return *table* with *columns* replaced or placed after :data:`_TABLE_ANCHOR` (else at the end)."""
    table = table.drop(columns=[name for name in (HARMONIZED_LAYER, HARMONIZED_ERROR_LAYER) if name in table.columns])
    position = table.columns.get_loc(_TABLE_ANCHOR) + 1 if _TABLE_ANCHOR in table.columns else len(table.columns)
    for offset, (name, values) in enumerate(columns.items()):
        table.insert(int(position) + offset, name, values)
    return table


def _harmonize_table(response: ad.AnnData, ranges: pd.DataFrame, with_error: bool) -> None:
    """Add the harmonized AUC (and its error) to ``uns["replicate_fits"]``, over the drug's layer bounds."""
    table = response.uns.get(REPLICATE_FITS_KEY)
    if table is None:
        return
    lacking = [name for name in (_DRUG_COLUMN, *PARAMETERS) if name not in table.columns]
    if lacking:
        logger.warning("uns['%s'] did not get %s, columns missing: %s", REPLICATE_FITS_KEY, HARMONIZED_LAYER, lacking)
        return
    table_error = with_error and all(name in table.columns for name in (*ERRORS, *COVARIANCES.values()))
    area, error = table_range_auc(table, ranges[LOW], ranges[HIGH], with_error=table_error)
    columns = {HARMONIZED_LAYER: area} if error is None else {HARMONIZED_LAYER: area, HARMONIZED_ERROR_LAYER: error}
    response.uns[REPLICATE_FITS_KEY] = _set_table_columns(table, columns)


def add_harmonized_auc(response: ad.AnnData) -> None:
    """Add the AUC over one concentration range per drug to a dataset's response, in place.

    A drug's range runs from the median of its curves' ``min_concentration`` to the median of their
    ``max_concentration`` (µM), so every curve of the drug is integrated over the same range and the values
    are comparable between the curves of that drug even where screens tested it over different ranges.
    Curves tested over a narrower range are extended along their fitted curve; the error grows with that
    extension. Adds:

    * the layer ``AUC_harmonized``: the area under each curve's fitted four-parameter logistic over its
      drug's range, normalised by the range's width in log10 units (:func:`drevalpy.data._logistic.auc`);
      NaN where the drug has no finite range or a curve parameter is NaN;
    * the layer ``AUC_harmonized_error``: its delta-method standard error from the ``*_error`` and ``cov_*``
      layers. Without them it is skipped with one warning, and an earlier one is removed;
    * the ``var`` columns ``auc_harmonized_low`` and ``auc_harmonized_high``: the range per drug;
    * if ``uns["replicate_fits"]`` is present, its columns ``AUC_harmonized`` and ``AUC_harmonized_error``:
      each series' curve over its drug's range above.

    Running it again recomputes and overwrites every addition, so it can follow a change of the drug axis,
    such as merging duplicate drug IDs.

    :param response: A response with the parameter layers ``pEC50`` (or ``X`` holding it, as
        ``uns["x_column"]`` names), ``slope``, ``front`` and ``back``, and ``min_concentration`` and
        ``max_concentration`` in µM.
    :raises InvalidInputError: If a parameter or range layer is missing; the error names them.
    """
    lacking = _missing([response], ["response"], (*PARAMETERS, *RANGES)).get("response")
    if lacking:
        raise InvalidInputError(f"{HARMONIZED_LAYER} needs the curve layers {', '.join(lacking)}, missing in response")
    errors_lacking = _missing([response], ["response"], (*ERRORS, *COVARIANCES.values())).get("response")
    if errors_lacking:
        missing = ", ".join(errors_lacking)
        logger.warning("%s was not computed, the parameter errors are missing: %s", HARMONIZED_ERROR_LAYER, missing)
        response.layers.pop(HARMONIZED_ERROR_LAYER, None)
    ranges = drug_ranges([response])
    area, error = range_auc(response, ranges[LOW].to_numpy(), ranges[HIGH].to_numpy(), with_error=not errors_lacking)
    response.layers[HARMONIZED_LAYER] = area
    if error is not None:
        response.layers[HARMONIZED_ERROR_LAYER] = error
    response.var[HARMONIZED_LOW] = ranges[LOW].to_numpy()
    response.var[HARMONIZED_HIGH] = ranges[HIGH].to_numpy()
    _harmonize_table(response, ranges, with_error=not errors_lacking)


def drop_harmonized(stacked: ad.AnnData) -> None:
    """Remove the within-dataset harmonized AUC from a stacked response, in place, logging once if there was any.

    Each input's harmonized range is its own, so stacked values of different studies are not comparable;
    ``AUC_shared`` is their cross-study counterpart.

    :param stacked: The stacked response of :func:`drevalpy.data.concat`.
    """
    layers = [name for name in (HARMONIZED_LAYER, HARMONIZED_ERROR_LAYER) if name in stacked.layers]
    columns = [name for name in (HARMONIZED_LOW, HARMONIZED_HIGH) if name in stacked.var.columns]
    table = stacked.uns.get(REPLICATE_FITS_KEY)
    table_columns = (
        [] if table is None else [name for name in (HARMONIZED_LAYER, HARMONIZED_ERROR_LAYER) if name in table.columns]
    )
    if not (layers or columns or table_columns):
        return
    for name in layers:
        del stacked.layers[name]
    stacked.var = stacked.var.drop(columns=columns)
    if table_columns:
        stacked.uns[REPLICATE_FITS_KEY] = table.drop(columns=table_columns)
    logger.info(
        "concat dropped %s: each study's range is its own; %s integrates over a range all studies tested",
        ", ".join(dict.fromkeys([*layers, *columns, *table_columns])),
        SHARED_LAYER,
    )


def add_shared_auc(stacked: ad.AnnData, responses: Sequence[ad.AnnData], names: Sequence[str]) -> None:
    """Add the ``AUC_shared`` layer, its error and its ``var`` bounds to a stacked response, in place.

    Each curve's AUC is :func:`drevalpy.data._logistic.auc` over the bounds of its drug (see
    :func:`drug_ranges`), NaN where the drug has no common range or the curve has a NaN parameter.
    If an input lacks one of ``pEC50`` (in ``X`` or a layer), ``slope``, ``front``, ``back``,
    ``min_concentration`` or ``max_concentration``, nothing is added and one warning names them. If an
    input lacks a ``*_error`` or ``cov_*`` layer, ``AUC_shared_error`` alone is skipped with one warning.

    :param stacked: The result of stacking *responses*.
    :param responses: The response of each input.
    :param names: Dataset name of each input, for the warnings.
    """
    lacking = _missing(responses, names, (*PARAMETERS, *RANGES))
    if lacking:
        logger.warning("concat did not compute %s, curve metrics missing in %s", SHARED_LAYER, _describe(lacking))
        return
    errors_lacking = _missing(responses, names, (*ERRORS, *COVARIANCES.values()))
    if errors_lacking:
        logger.warning(
            "concat did not compute %s, parameter errors missing in %s", SHARED_ERROR_LAYER, _describe(errors_lacking)
        )
    ranges = drug_ranges(responses).reindex(stacked.var_names)
    area, error = range_auc(stacked, ranges[LOW].to_numpy(), ranges[HIGH].to_numpy(), with_error=not errors_lacking)
    stacked.layers[SHARED_LAYER] = area
    if error is not None:
        stacked.layers[SHARED_ERROR_LAYER] = error
    stacked.var[SHARED_LOW] = ranges[LOW].to_numpy()
    stacked.var[SHARED_HIGH] = ranges[HIGH].to_numpy()
