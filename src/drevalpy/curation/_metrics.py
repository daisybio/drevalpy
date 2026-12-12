"""The curve metrics: renamed from CurveCurator's output, the derived ones, and the AnnData they are pivoted into."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from drevalpy.curation._series import split_names
from drevalpy.types.data.views import X_MEASURE_KEY
from drevalpy.types.enums import Regulation

if TYPE_CHECKING:
    import anndata

_COLUMN_RENAME = {
    "pEC50": "pEC50",
    "Curve Slope": "slope",
    "Curve Front": "front",
    "Curve Back": "back",
    "Curve Fold Change": "fold_change",
    "Curve AUC": "AUC",
    "Curve RMSE": "RMSE",
    "Curve R2": "R2",
    "Curve P_Value": "p_value",
    "Curve Log P_Value": "log_p_value",
    "Curve F_Value": "f_value",
    "Curve F_Value SAM Corrected": "f_value_sam",
    "Curve Relevance Score": "relevance_score",
    "Curve Regulation": "regulation",
    "Signal Quality": "signal_quality",
    # Per-parameter standard errors. CurveCurator computes these on every fit at
    # every speed, from a Moore-Penrose pseudo-inverse of the Jacobian
    # (``models.LogisticModel.calculate_parameter_error``), and emits them in
    # ``quantification.add_logistic_model``'s ``fit_cols``. They are the only
    # per-curve uncertainty estimate the pipeline produces, so they are kept.
    "pEC50 Error": "pec50_error",
    "Curve Slope Error": "slope_error",
    "Curve Front Error": "front_error",
    "Curve Back Error": "back_error",
}

#: The off-diagonal parameter covariances CurveCurator emits, by its column name. The diagonal
#: is the square of the ``*_error`` metrics, so it is not stored twice.
COVARIANCE_COLUMNS = {
    "Curve Cov pEC50 Slope": "cov_pec50_slope",
    "Curve Cov pEC50 Front": "cov_pec50_front",
    "Curve Cov pEC50 Back": "cov_pec50_back",
    "Curve Cov Slope Front": "cov_slope_front",
    "Curve Cov Slope Back": "cov_slope_back",
    "Curve Cov Front Back": "cov_front_back",
}

#: Metrics that need the tested concentration range of a curve: the range itself (µM), the
#: censoring flag (:data:`drevalpy.data._logistic.IC50_RANGE_CODES`) and the delta-method errors.
RANGE_METRICS = ("min_concentration", "max_concentration", "ic50_range", "ln_ic50_error", "auc_error")

#: Layers counting what a pooled curve was fitted from: its eligible series and the distinct
#: cultures, plates and screens among them (NaN where none of its series records that level).
COMPOSITION_LAYERS = ("n_series", "n_cultures", "n_plates", "n_screens")

_LABEL_COLUMNS = ["sample", "drug"]

#: The curve metric a curated response holds as ``X``, which its ``uns`` names under ``x_column``.
X_MEASURE = "pEC50"

#: Metrics derived here rather than read from the fit.
DERIVED_METRICS = ("EC50", "IC50", "LN_IC50")

#: The curve metrics stored as layers: every fitted metric except the measure ``X`` holds, and the derived ones.
LAYER_METRICS = (*DERIVED_METRICS, *(metric for metric in _COLUMN_RENAME.values() if metric != X_MEASURE))

#: How the ``regulation`` layer encodes CurveCurator's ``Curve Regulation``.
REGULATION_ENCODING = {Regulation.UP: 1, Regulation.DOWN: -1, Regulation.NOT: 0}

_KEEP_COLUMNS = [*_LABEL_COLUMNS, *_COLUMN_RENAME.values(), *DERIVED_METRICS]


def _compute_ic50(front: np.ndarray, back: np.ndarray, slope: np.ndarray, pec50: np.ndarray) -> np.ndarray:
    """Compute IC50 in uM from fitted curve parameters using closed-form solution."""
    with np.errstate(invalid="ignore"):
        pec50_um = pec50 - 6
        return np.power(10, (np.log10((front - 0.5) / (0.5 - back)) - slope * pec50_um) / slope)


def postprocess(groups: list[pd.DataFrame]) -> pd.DataFrame:
    """Extract/rename metrics from curve_curator output and compute derived metrics.

    Raises ``KeyError`` if a fitted frame is missing a metric curve_curator is expected to emit.
    Silently dropping one is what lost the per-curve errors for a year.

    :param groups: Fitted DataFrames from curve_curator, one per concentration-range group.

    :returns: Single DataFrame with columns: sample, drug, plus all metric columns.
        All curves are preserved (no filtering). The label columns hold whatever
        ``sample``/``drug`` values were fitted, so native identifiers survive the
        round trip - as strings, because they travel through curve_curator's
        ``Name`` column.
    """
    frames: list[pd.DataFrame] = []

    for fitted_df in groups:
        _require_metric_columns(fitted_df)
        df = fitted_df.copy()

        df[_LABEL_COLUMNS] = split_names(df["Name"])

        df = df.rename(columns=_COLUMN_RENAME)

        df["EC50"] = np.power(10, -df["pEC50"].values) * 1e6

        df["IC50"] = _compute_ic50(
            front=df["front"].values,
            back=df["back"].values,
            slope=df["slope"].values,
            pec50=df["pEC50"].values,
        )
        df["LN_IC50"] = np.log(df["IC50"].values)

        frames.append(df[_KEEP_COLUMNS])

    return pd.concat(frames, ignore_index=True)


def _require_metric_columns(fitted_df: pd.DataFrame) -> None:
    """Fail loudly when curve_curator did not emit a metric we rename."""
    missing = [column for column in _COLUMN_RENAME if column not in fitted_df.columns]
    if missing:
        raise KeyError(f"curve_curator output is missing expected metric column(s): {missing}")


def _pivot_metric(df: pd.DataFrame, metric: str, samples: pd.Index, drugs: pd.Index) -> np.ndarray:
    """Pivot a single metric column into a (samples x drugs) matrix."""
    pivoted = pd.pivot_table(df, values=metric, index="sample", columns="drug", aggfunc="first")
    return pivoted.reindex(index=samples, columns=drugs).values


def build_anndata(df: pd.DataFrame) -> anndata.AnnData:
    """Convert a flat metrics DataFrame into an AnnData with (samples x drugs) shape.

    :param df: DataFrame with columns: sample, drug, pEC50, and all other metric columns.

    :returns: AnnData where X is the pEC50 matrix, named in ``uns``, and all other metrics are stored as layers.
    """
    import anndata

    samples = pd.Index(sorted(df["sample"].unique()))
    drugs = pd.Index(sorted(df["drug"].unique()))

    x_matrix = _pivot_metric(df, X_MEASURE, samples, drugs)

    work_df = df.copy()
    work_df["regulation"] = work_df["regulation"].map(REGULATION_ENCODING).astype(float)

    layers: dict[str, np.ndarray] = {}
    for metric in LAYER_METRICS:
        if metric in work_df.columns:
            layers[metric] = _pivot_metric(work_df, metric, samples, drugs)

    return anndata.AnnData(
        X=x_matrix.astype(np.float32),
        obs=pd.DataFrame(index=samples),
        var=pd.DataFrame(index=drugs),
        layers={k: v.astype(np.float32) for k, v in layers.items()},
        uns={X_MEASURE_KEY: X_MEASURE},
    )
