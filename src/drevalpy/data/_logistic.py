"""The four-parameter log-logistic curve CurveCurator fits, in closed form.

CurveCurator models viability at log10 molar concentration ``x`` as
``(front - back) / (1 + 10 ** (slope * (x + pec50))) + back``. Concentrations here are in µM,
as everywhere in drevalpy; each function converts to log10 molar itself. Curation uses this
module per curve (censoring flag, derived errors) and :func:`drevalpy.data.concat` across
datasets (the AUC over a shared range), so both compute the curve the same way.

Every function is vectorised over curves: the fields of :class:`CurveParams` and the
concentration bounds are equally long 1-d arrays, and a curve with any NaN input gives NaN.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: Codes of the censoring flag :func:`ic50_range` returns, by name.
IC50_RANGE_CODES = {"below": -1, "within": 0, "above": 1}

#: Order of the parameters in a covariance matrix, as CurveCurator orders them.
PARAMETER_ORDER = ("pec50", "slope", "front", "back")


class CurveParams(NamedTuple):
    """The fitted parameters of curves, one array element per curve.

    :param pec50: -log10 of the EC50 in molar.
    :param slope: Hill slope.
    :param front: Viability at concentration zero.
    :param back: Viability at infinite concentration.
    """

    pec50: np.ndarray
    slope: np.ndarray
    front: np.ndarray
    back: np.ndarray


def viability(params: CurveParams, concentration_um: np.ndarray) -> np.ndarray:
    """Viability of each curve at a concentration.

    :param params: The curves.
    :param concentration_um: One concentration per curve, in µM.
    :returns: The fitted viability per curve.
    """
    raise NotImplementedError


def auc(params: CurveParams, low_um: np.ndarray, high_um: np.ndarray) -> np.ndarray:
    """Area under each curve over ``[low_um, high_um]``, normalised by the width of that range in log10 units.

    For a curve's own tested range this is CurveCurator's ``Curve AUC``.

    :param params: The curves.
    :param low_um: Lower bound per curve, in µM.
    :param high_um: Upper bound per curve, in µM.
    :returns: The normalised area per curve; NaN where ``low_um >= high_um``.
    """
    raise NotImplementedError


def ln_ic50(params: CurveParams) -> np.ndarray:
    """Natural log of each curve's IC50 in µM, the concentration of 50% viability.

    :param params: The curves.
    :returns: ``ln(IC50)`` per curve; NaN where the curve never reaches 50% viability.
    """
    raise NotImplementedError


def ic50_range(params: CurveParams, min_um: np.ndarray, max_um: np.ndarray) -> np.ndarray:
    """Where each curve's IC50 lies relative to the tested range, read from the fitted curve.

    In this order: :data:`IC50_RANGE_CODES` ``below`` (-1) if viability at *min_um* is under 0.5,
    ``above`` (1) if viability at *max_um* is over 0.5, else ``within`` (0). Defined for every
    fitted curve, including those whose IC50 is NaN because they never reach 50%.

    :param params: The curves.
    :param min_um: Lowest tested concentration per curve, in µM.
    :param max_um: Highest tested concentration per curve, in µM.
    :returns: The code per curve as float (NaN where any input is NaN).
    """
    raise NotImplementedError


def covariance(errors: CurveParams, covariances: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
    """Assemble each curve's 4x4 parameter covariance matrix.

    :param errors: The standard errors of the parameters (the square roots of the diagonal).
    :param covariances: The off-diagonal entries, keyed by a pair of :data:`PARAMETER_ORDER` names
        (in that order, e.g. ``("pec50", "slope")``); all six pairs are required.
    :returns: An array of shape ``(n_curves, 4, 4)``, symmetric, in :data:`PARAMETER_ORDER`.
    """
    raise NotImplementedError


def errors(
    params: CurveParams, cov: np.ndarray, min_um: np.ndarray, max_um: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Delta-method standard errors of ``ln(IC50)`` and of the AUC over the tested range.

    :param params: The curves.
    :param cov: The parameter covariance per curve, shape ``(n_curves, 4, 4)``, see :func:`covariance`.
    :param min_um: Lowest tested concentration per curve, in µM.
    :param max_um: Highest tested concentration per curve, in µM.
    :returns: The standard error of :func:`ln_ic50` (NaN where that is NaN) and of :func:`auc`
        over ``[min_um, max_um]``.
    """
    raise NotImplementedError
