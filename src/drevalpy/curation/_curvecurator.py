"""CurveCurator's input, its config and the calls into it.

CurveCurator fits a wide frame: one row per curve, labelled ``<sample>|<drug>`` in ``Name``, and
one ``Raw <i>`` column per concentration, the untreated controls (concentration 0, intensity 1)
first. Its config lists the concentrations of those columns (under CurveCurator's key ``doses``),
so the curves of one frame share one concentration range: :func:`concentration_range_groups`
pivots a long viability table into one frame per group, and :func:`config` is the config of a
group. A chunk of :mod:`drevalpy.curation._plan` is a slice of
such a frame.

**Normalization.** CurveCurator's normalization factors are column medians over the rows it is
handed, so normalizing inside each chunk would make the result depend on the chunk size.
:func:`normalize` computes the factors once over a whole group and writes them back into the
``Raw`` columns, and every fit runs with normalization off. ``Signal Quality``, which
CurveCurator derives from the raw controls, would change meaning on the overwritten columns: it
is carried under :data:`PRE_NORM_SIGNAL_QUALITY` and :func:`fit` puts it back.

**Failures** become rows, never a crash or a silent gap:

* a curve CurveCurator drops (too many missing values) gets ``status = "fit_failed"`` and NaN
  metrics;
* a frame in which it drops every curve ends with a bare ``exit()`` inside CurveCurator, which
  :func:`fit` turns into an empty result;
* a group with too few curves for the SAM significance thresholding keeps its fits, with NaN in
  the three columns that thresholding writes (:func:`threshold`).

Every fit is ordinary least squares: the pinned CurveCurator fork fails partway through an MLE
fit (``_Model.fit_mle() got an unexpected keyword argument 'weights'``).
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import NoReturn

import numpy as np
import pandas as pd

from drevalpy.curation._series import LABEL_SEPARATOR
from drevalpy.data.quality import ALPHA, FC_LIM
from drevalpy.errors import InvalidInputError

logger = logging.getLogger(__name__)


class FitSpeed(StrEnum):
    """Fitting thoroughness levels CurveCurator accepts.

    ``EXHAUSTIVE`` is the default and the only one the curation pipeline should use: ``FAST`` takes a single shot
    from one initial guess, which is what made published pEC50 values depend on the starting point. The cheaper
    levels stay reachable because the test suite fits hundreds of curves whose exact parameters it does not assert.
    """

    FAST = "fast"
    STANDARD = "standard"
    EXHAUSTIVE = "exhaustive"
    BASINHOPPING = "basinhopping"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown level with the list of known ones.

        :param value: The name that matched no member.
        :raises InvalidInputError: Always.
        """
        raise InvalidInputError(
            f"fit_speed={value!r} is not supported; expected one of {[level.value for level in cls]}."
        )


DEFAULT_FIT_SPEED = FitSpeed.EXHAUSTIVE

#: Column of a fit's rows telling whether a curve was fitted.
STATUS_COLUMN = "status"

#: Column holding ``Signal Quality`` as computed from the pre-normalization raw controls. Prefixed
#: so it cannot collide with a CurveCurator output column.
PRE_NORM_SIGNAL_QUALITY = "drevalpy Pre-Norm Signal Quality"

#: Columns CurveCurator's SAM thresholding writes; NaN when a group is too small for it.
_SAM_COLUMNS = ("Curve F_Value SAM Corrected", "Curve Relevance Score", "Curve Regulation")


class Status(StrEnum):
    """Whether a curve, or a replicate's series, was fitted."""

    FITTED = "fitted"
    FIT_FAILED = "fit_failed"
    #: Named after the value that the published datasets carry in ``uns["replicate_fits"]``.
    TOO_FEW_DOSES = "too_few_doses"


def concentration_range_groups(viability: pd.DataFrame) -> list[tuple[pd.DataFrame, list[float], int]]:
    """Group a viability table by concentration range and pivot each group to CurveCurator's wide frame.

    Pairs are grouped by their highest concentration, their lowest concentration and their number of replicates,
    each only when it varies.

    :param viability: Long table with ``sample``, ``drug``, ``concentration``, ``intensity`` and
        optionally an integer ``replicate`` per pair; one intensity per concentration and replicate.
    :returns: For each group, its wide frame, the concentration of each ``Raw`` column and its number of
        replicates (the number of control columns).
    """
    df = viability.copy()
    has_replicate = "replicate" in df.columns
    df["min_concentration"] = df.groupby(["sample", "drug"])["concentration"].transform("min")
    df["max_concentration"] = df.groupby(["sample", "drug"])["concentration"].transform("max")
    groupby = [column for column in ("max_concentration", "min_concentration") if df[column].nunique() > 1]
    if has_replicate:
        df["nreplicates"] = df.groupby(["sample", "drug"])["replicate"].transform("nunique")
        if df["nreplicates"].nunique() > 1:
            groupby.append("nreplicates")
    groups = [frame for _, frame in df.groupby(groupby)] if groupby else [df]
    return [_wide(frame, has_replicate) for frame in groups]


def _wide(group: pd.DataFrame, has_replicate: bool) -> tuple[pd.DataFrame, list[float], int]:
    """Pivot one group to the wide frame, with a control column of intensity 1 per replicate."""
    if has_replicate:
        n_replicates = group["replicate"].nunique()
        wide = group.pivot(index=["sample", "drug"], columns=["concentration", "replicate"], values="intensity")
        controls = pd.DataFrame({(0.0, replicate): 1.0 for replicate in range(n_replicates)}, index=wide.index)
    else:
        n_replicates = 1
        wide = group.pivot(index=["sample", "drug"], columns=["concentration"], values="intensity")
        controls = pd.DataFrame({0.0: 1.0}, index=wide.index)
    wide = pd.concat([controls, wide], axis=1)
    columns = wide.columns.sort_values()
    concentrations = columns.get_level_values(0).to_list()
    wide = wide[columns]
    wide.insert(0, "Name", [LABEL_SEPARATOR.join(map(str, labels)) for labels in wide.index.tolist()])
    wide.columns = ["Name"] + [f"Raw {i}" for i in range(len(concentrations))]
    return wide.reset_index(drop=True), concentrations, n_replicates


def config(concentrations: list[float], n_replicates: int, fit_speed: FitSpeed) -> dict:
    """Return the CurveCurator config of a group, equivalent to a parsed TOML file.

    Normalization is off: :func:`normalize` normalizes a group before it is split.

    :param concentrations: The concentration of each ``Raw`` column, controls (concentration 0)
        included.
    :param n_replicates: Number of control columns.
    :param fit_speed: Fitting thoroughness.
    :returns: The config, with CurveCurator's defaults filled in.
    """
    from curve_curator.toml_parser import set_default_values

    return set_default_values(
        {
            "__file__": {"Path": "/tmp/dummy.toml"},  # noqa: S108
            "Meta": {"id": "drevalpy", "description": "drevalpy curation", "condition": "", "treatment_time": "72 h"},
            "Experiment": {
                "experiments": list(range(len(concentrations))),
                "doses": concentrations,
                "dose_scale": "1e-06",
                "dose_unit": "uM",
                "control_experiment": list(range(n_replicates)),
                "measurement_type": "OTHER",
                "data_type": "OTHER",
                "search_engine": "OTHER",
                "search_engine_version": "0",
            },
            "Paths": {
                "input_file": "/tmp/input.tsv",  # noqa: S108
                "curves_file": "/tmp/curves.tsv",  # noqa: S108
                "normalization_file": "/tmp/norm.txt",  # noqa: S108
                "mad_file": "/tmp/mad.txt",  # noqa: S108
                "dashboard": "/tmp/dashboard.html",  # noqa: S108
            },
            "Processing": {
                "available_cores": 1,
                "max_missing": max(len(concentrations) - 5, 0),
                "imputation": False,
                "normalization": False,
            },
            "Curve Fit": {
                "type": "OLS",
                "speed": str(fit_speed),
                "max_iterations": 1000,
                "interpolation": False,
                "control_fold_change": True,
            },
            "F Statistic": {"optimized_dofs": True, "alpha": ALPHA, "fc_lim": FC_LIM},
        }
    )


def normalize(frame: pd.DataFrame, group_config: dict) -> pd.DataFrame:
    """Median-normalize a whole group in one pass, as CurveCurator would.

    :param frame: The group's wide frame.
    :param group_config: The group's :func:`config`.
    :returns: A copy whose ``Raw`` columns hold normalized intensities and which carries
        :data:`PRE_NORM_SIGNAL_QUALITY`.
    """
    from curve_curator import quantification, toolbox

    experiments = np.array(group_config["Experiment"]["experiments"])
    raw = toolbox.build_col_names("Raw {}", experiments)
    normalized = toolbox.build_col_names("Normalized {}", experiments)
    concentrations = np.array(group_config["Experiment"]["doses"], dtype=float)
    controls = toolbox.build_col_names("Raw {}", np.array(group_config["Experiment"]["control_experiment"]))

    work = quantification.filter_nans(frame, raw[concentrations != 0.0], group_config["Processing"]["max_missing"])
    signal_quality = np.log2(work[controls].mean(axis=1))
    work, factors = quantification.normalize_values(work, raw, normalized)
    work[raw] = work[normalized].to_numpy()
    work = work.drop(columns=list(normalized))
    work[PRE_NORM_SIGNAL_QUALITY] = signal_quality
    logger.info("Normalization factors for a group of %d curves: %s", len(work), factors.round(4).to_dict())
    return work


def fit(frame: pd.DataFrame, group_config: dict) -> pd.DataFrame:
    """Fit the curves of a wide frame with CurveCurator, on one core.

    CurveCurator ends a run with a bare ``exit()`` (``SystemExit(None)``) when missing values
    leave no curve to fit; that is a legitimate empty result.

    :param frame: Curves of one group, as :func:`concentration_range_groups` returns them.
    :param group_config: The group's :func:`config`.
    :returns: The fitted curves, or an empty frame if CurveCurator dropped every curve.
    :raises RuntimeError: If CurveCurator exits with a code other than ``None``.
    """
    from curve_curator import quantification

    try:
        result = quantification.run_pipeline(frame, group_config)
    except SystemExit as exc:
        if exc.code is None:
            logger.warning("CurveCurator dropped all %d curves of a chunk (missing values)", len(frame))
            return pd.DataFrame()
        raise RuntimeError(f"CurveCurator exited with code {exc.code!r}") from exc
    if PRE_NORM_SIGNAL_QUALITY in result.columns:
        result["Signal Quality"] = result.pop(PRE_NORM_SIGNAL_QUALITY)
    return result


def threshold(fitted: pd.DataFrame, group_config: dict) -> pd.DataFrame:
    """Apply a group's significance thresholds, or NaN the SAM columns if it is too small for them.

    The thresholds run once over every fitted curve of a group, so the result does not depend
    on how the group was split.

    :param fitted: The fitted curves of one group.
    :param group_config: The group's :func:`config`.
    :returns: *fitted* with the SAM columns.
    :raises ValueError: If CurveCurator's thresholding fails for another reason than a group too
        small for it.
    """
    from curve_curator import thresholding

    try:
        return thresholding.apply_significance_thresholds(fitted, group_config)
    except ValueError as exc:
        if "number of model parameters" not in str(exc):
            raise
    logger.warning("Too few curves (%d) in a group for significance thresholding, skipping SAM", len(fitted))
    for column in _SAM_COLUMNS:
        fitted[column] = np.nan
    return fitted
