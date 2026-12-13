"""The four-parameter log-logistic curve CurveCurator fits, in closed form.

CurveCurator models viability at log10 molar concentration ``x`` as
``(front - back) / (1 + 10 ** (slope * (x + pec50))) + back``. Concentrations here are in µM,
as everywhere in drevalpy; each function converts to log10 molar itself. Curation uses this
module per curve (censoring flag, derived errors) and :func:`drevalpy.data.concat` across
datasets (the AUC over a shared range), so both compute the curve the same way.

The AUC integrates over the log10 range ``[log10(low), log10(high)]`` and divides by the
width of that range (a reference area of 1, i.e. no regulation). CurveCurator's own ``Curve AUC``
(``quantification.fit_model``: ``M1.calculate_auc(x)``) integrates over the min and max of the
*finite* x of the fitted points; the control at concentration zero is ``-inf`` there and drops
out, so its range is exactly the lowest and highest tested non-zero concentration (of the wells
with a finite response). :func:`auc` over ``[min_um, max_um]`` therefore equals ``Curve AUC``.

Every function is vectorised over curves: the fields of :class:`CurveParams` and the
concentration bounds are equally long 1-d arrays, and a curve with any NaN input gives NaN.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

_LN10 = float(np.log(10.0))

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


def _log_molar(concentration_um: np.ndarray) -> np.ndarray:
    """log10 molar concentration from µM; NaN for non-positive input."""
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log10(np.asarray(concentration_um, dtype=float)) - 6.0
    return np.where(np.isfinite(x), x, np.nan)


def _softplus_log10(u: np.ndarray) -> np.ndarray:
    """``log10(1 + 10 ** u)`` without overflow."""
    return np.logaddexp(0.0, u * _LN10) / _LN10


def _sigmoid_ln(u: np.ndarray) -> np.ndarray:
    """``10**u / (1 + 10**u)`` without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * u * _LN10))


def viability(params: CurveParams, concentration_um: np.ndarray) -> np.ndarray:
    """Viability of each curve at a concentration.

    :param params: The curves.
    :param concentration_um: One concentration per curve, in µM.
    :returns: The fitted viability per curve.
    """
    x = _log_molar(concentration_um)
    u = params.slope * (x + params.pec50)
    return (params.front - params.back) * (1.0 - _sigmoid_ln(u)) + params.back


def _auc_and_gradient(params: CurveParams, low_um: np.ndarray, high_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the AUC and its analytic gradient, shape ``(n, 4)`` in :data:`PARAMETER_ORDER`."""
    pec50, slope, front, back = params
    x0, x1 = _log_molar(low_um), _log_molar(high_um)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        width = np.where(x1 > x0, x1 - x0, np.nan)
        diff = front - back

        def primitive(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            u = slope * (x + pec50)
            soft = _softplus_log10(u)
            value = front * x - diff / slope * soft
            sig = _sigmoid_ln(u)
            d_pec50 = -diff * sig
            d_slope = -diff * (sig * (x + pec50) / slope - soft / slope**2)
            d_front = x - soft / slope
            d_back = soft / slope
            return value, np.stack([d_pec50, d_slope, d_front, d_back], axis=-1)

        f0, g0 = primitive(x0)
        f1, g1 = primitive(x1)
        return (f1 - f0) / width, (g1 - g0) / width[:, None]


def auc(params: CurveParams, low_um: np.ndarray, high_um: np.ndarray) -> np.ndarray:
    """Area under each curve over ``[low_um, high_um]``, normalised by the width of that range in log10 units.

    For a curve's own tested range (lowest and highest non-zero tested concentration) this is
    CurveCurator's ``Curve AUC``.

    :param params: The curves.
    :param low_um: Lower bound per curve, in µM.
    :param high_um: Upper bound per curve, in µM.
    :returns: The normalised area per curve; NaN where ``low_um >= high_um``.
    """
    return _auc_and_gradient(params, low_um, high_um)[0]


def _ln_ic50_and_gradient(params: CurveParams) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``ln(IC50)`` and its analytic gradient, shape ``(n, 4)`` in :data:`PARAMETER_ORDER`."""
    pec50, slope, front, back = params
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ratio = (front - 0.5) / (0.5 - back)
        ln_ratio = np.log(ratio)
        value = ln_ratio / slope - _LN10 * (pec50 - 6.0)
        grad = np.stack(
            [
                np.full_like(value, -_LN10),
                -ln_ratio / slope**2,
                1.0 / (slope * (front - 0.5)),
                1.0 / (slope * (0.5 - back)),
            ],
            axis=-1,
        )
    valid = np.isfinite(value)
    return np.where(valid, value, np.nan), np.where(valid[:, None], grad, np.nan)


def ln_ic50(params: CurveParams) -> np.ndarray:
    """Natural log of each curve's IC50 in µM, the concentration of 50% viability.

    :param params: The curves.
    :returns: ``ln(IC50)`` per curve; NaN where the curve never reaches 50% viability.
    """
    return _ln_ic50_and_gradient(params)[0]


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
    at_min = viability(params, min_um)
    at_max = viability(params, max_um)
    with np.errstate(invalid="ignore"):
        code = np.where(
            at_min < 0.5,
            float(IC50_RANGE_CODES["below"]),
            np.where(at_max > 0.5, float(IC50_RANGE_CODES["above"]), float(IC50_RANGE_CODES["within"])),
        )
    return np.where(np.isnan(at_min) | np.isnan(at_max), np.nan, code)


def covariance(errors: CurveParams, covariances: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
    """Assemble each curve's 4x4 parameter covariance matrix.

    :param errors: The standard errors of the parameters (the square roots of the diagonal).
    :param covariances: The off-diagonal entries, keyed by a pair of :data:`PARAMETER_ORDER` names
        (in that order, e.g. ``("pec50", "slope")``); all six pairs are required.
    :returns: An array of shape ``(n_curves, 4, 4)``, symmetric, in :data:`PARAMETER_ORDER`.
    :raises ValueError: If a pair is missing.
    """
    n = len(errors.pec50)
    cov = np.empty((n, 4, 4), dtype=float)
    for i, name in enumerate(PARAMETER_ORDER):
        cov[:, i, i] = np.asarray(getattr(errors, name), dtype=float) ** 2
    for i in range(4):
        for j in range(i + 1, 4):
            key = (PARAMETER_ORDER[i], PARAMETER_ORDER[j])
            if key not in covariances:
                raise ValueError(f"Covariance of {key} is missing; all pairs of {PARAMETER_ORDER} are required.")
            cov[:, i, j] = cov[:, j, i] = np.asarray(covariances[key], dtype=float)
    return cov


def _delta_se(gradient: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """``sqrt(g^T Σ g)`` per curve; NaN for any NaN or a negative quadratic form."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.einsum("ni,nij,nj->n", gradient, cov, gradient))


def auc_error(params: CurveParams, cov: np.ndarray, low_um: np.ndarray, high_um: np.ndarray) -> np.ndarray:
    """Delta-method standard error of :func:`auc` over ``[low_um, high_um]``.

    :param params: The curves.
    :param cov: The parameter covariance per curve, shape ``(n_curves, 4, 4)``, see :func:`covariance`.
    :param low_um: Lower bound per curve, in µM.
    :param high_um: Upper bound per curve, in µM.
    :returns: The standard error per curve; NaN where the AUC is NaN or the covariance is not positive semi-definite.
    """
    return _delta_se(_auc_and_gradient(params, low_um, high_um)[1], cov)


def errors(
    params: CurveParams, cov: np.ndarray, min_um: np.ndarray, max_um: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Delta-method standard errors of ``ln(IC50)`` and of the AUC over the tested range.

    Both gradients are analytic and exact (the AUC through the closed-form antiderivative), so
    no step size has to be chosen and the cost is a few array operations over all curves.

    :param params: The curves.
    :param cov: The parameter covariance per curve, shape ``(n_curves, 4, 4)``, see :func:`covariance`.
    :param min_um: Lowest tested concentration per curve, in µM.
    :param max_um: Highest tested concentration per curve, in µM.
    :returns: The standard error of :func:`ln_ic50` (NaN where that is NaN) and of :func:`auc`
        over ``[min_um, max_um]``.
    """
    _, ic50_grad = _ln_ic50_and_gradient(params)
    _, auc_grad = _auc_and_gradient(params, min_um, max_um)
    return _delta_se(ic50_grad, cov), _delta_se(auc_grad, cov)
