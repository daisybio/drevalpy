"""Tests for :mod:`drevalpy.data._logistic`, the closed-form log-logistic curve."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from drevalpy.curation import curate
from drevalpy.curation._metrics import _compute_ic50
from drevalpy.data._logistic import (
    PARAMETER_ORDER,
    CurveParams,
    auc,
    covariance,
    errors,
    ic50_range,
    ln_ic50,
    viability,
)


def _params(pec50, slope, front, back) -> CurveParams:
    return CurveParams(*(np.atleast_1d(np.asarray(v, dtype=float)) for v in (pec50, slope, front, back)))


def _reference(params: CurveParams, conc_um: float) -> np.ndarray:
    x = np.log10(conc_um * 1e-6)
    return (params.front - params.back) / (1 + 10 ** (params.slope * (x + params.pec50))) + params.back


PARAMS = _params([6.0, 5.0, 7.5, 4.0], [1.0, 2.0, 0.7, 1.3], [1.0, 0.9, 1.05, 1.0], [0.1, 0.4, 0.0, 0.6])


def test_viability_matches_formula() -> None:
    conc = np.array([0.01, 1.0, 10.0, 300.0])
    expected = np.array([_reference(_params(*(f[i] for f in PARAMS)), conc[i])[0] for i in range(4)])
    np.testing.assert_allclose(viability(PARAMS, conc), expected, rtol=1e-12)


def test_viability_is_half_way_at_the_ec50() -> None:
    params = _params(6.0, 1.0, 1.0, 0.0)
    np.testing.assert_allclose(viability(params, np.array([1.0])), [0.5])


def test_auc_matches_quadrature() -> None:
    low = np.array([0.001, 0.01, 0.1, 0.5])
    high = np.array([10.0, 30.0, 1000.0, 5.0])
    got = auc(PARAMS, low, high)
    for i in range(4):
        one = _params(*(f[i] for f in PARAMS))
        x0, x1 = np.log10(low[i] * 1e-6), np.log10(high[i] * 1e-6)
        area = quad(lambda x, one=one: float(_reference(one, 10**x * 1e6)[0]), x0, x1)[0]
        assert got[i] == pytest.approx(area / (x1 - x0), rel=1e-9)


def test_auc_is_nan_for_an_empty_or_invalid_range() -> None:
    one = _params(6.0, 1.0, 1.0, 0.0)
    assert np.isnan(auc(one, np.array([1.0]), np.array([1.0]))).all()
    assert np.isnan(auc(one, np.array([2.0]), np.array([1.0]))).all()
    assert np.isnan(auc(one, np.array([np.nan]), np.array([1.0]))).all()


def test_ln_ic50_matches_the_metrics_ic50() -> None:
    params = _params(
        [6.0, 5.0, 7.5, 4.0, 6.0], [1.0, 2.0, 0.7, 1.3, 1.0], [1.0, 0.9, 1.05, 0.3, 0.4], [0.1, 0.4, 0.0, 0.1, 0.0]
    )
    got = ln_ic50(params)
    with np.errstate(all="ignore"):
        expected = np.log(_compute_ic50(params.front, params.back, params.slope, params.pec50))
    finite = np.isfinite(expected)
    assert finite.sum() >= 3
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-12)
    assert np.isnan(got[~finite]).all()
    assert np.isnan(got[3]) and np.isnan(got[4])  # 0.5 above front / not reached


class TestIc50Range:
    def test_below_within_above(self) -> None:
        params = _params([6.0] * 3, [1.0] * 3, [1.0] * 3, [0.0] * 3)  # EC50 = IC50 = 1 uM
        got = ic50_range(params, np.array([10.0, 0.01, 1e-4]), np.array([100.0, 100.0, 0.1]))
        np.testing.assert_array_equal(got, [-1.0, 0.0, 1.0])

    def test_curve_that_never_reaches_half_is_above(self) -> None:
        params = _params(6.0, 1.0, 1.0, 0.7)
        assert np.isnan(ln_ic50(params)).all()
        np.testing.assert_array_equal(ic50_range(params, np.array([0.01]), np.array([100.0])), [1.0])

    def test_below_wins_over_above(self) -> None:
        params = _params(6.0, 1.0, 0.3, 0.0)  # under 0.5 everywhere
        np.testing.assert_array_equal(ic50_range(params, np.array([0.01]), np.array([100.0])), [-1.0])

    def test_increasing_curve(self) -> None:
        params = _params([6.0] * 3, [1.0] * 3, [0.0] * 3, [1.0] * 3)  # rises through 0.5 at 1 uM
        got = ic50_range(params, np.array([0.01, 10.0, 1e-4]), np.array([100.0, 100.0, 0.1]))
        np.testing.assert_array_equal(got, [-1.0, 1.0, -1.0])

    def test_nan_inputs(self) -> None:
        params = _params([6.0, np.nan, 6.0, 6.0], 1.0, 1.0, 0.0)
        got = ic50_range(params, np.array([0.01, 0.01, np.nan, 0.01]), np.array([100.0, 100.0, 100.0, np.nan]))
        assert np.isnan(got[1:]).all()
        assert got[0] == 0.0


def _covariance(n: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    base = rng.normal(size=(n, 4, 4))
    cov = np.einsum("nij,nkj->nik", base, base) * 0.0004 + np.eye(4) * np.array([0.01, 0.01, 0.0004, 0.0004])
    return cov


class TestErrors:
    def test_agree_with_monte_carlo(self) -> None:
        params = _params([6.0, 5.5], [1.2, 1.0], [1.0, 0.95], [0.1, 0.05])
        cov = _covariance(2)
        low, high = np.array([0.01, 0.01]), np.array([30.0, 30.0])
        se_ic50, se_auc = errors(params, cov, low, high)

        rng = np.random.default_rng(42)
        for i in range(2):
            theta = np.array([f[i] for f in params])
            draws = rng.multivariate_normal(theta, cov[i], size=40000)
            sampled = CurveParams(*(draws[:, j] for j in range(4)))
            n = len(draws)
            ic = ln_ic50(sampled)
            ar = auc(sampled, np.full(n, low[i]), np.full(n, high[i]))
            assert np.nanstd(ic) == pytest.approx(se_ic50[i], rel=0.05)
            assert np.std(ar) == pytest.approx(se_auc[i], rel=0.05)

    def test_nan_where_ln_ic50_is_nan(self) -> None:
        params = _params([6.0, 6.0], 1.0, [1.0, 1.0], [0.1, 0.8])
        se_ic50, se_auc = errors(params, _covariance(2), np.array([0.01] * 2), np.array([30.0] * 2))
        assert np.isfinite(se_ic50[0]) and np.isnan(se_ic50[1])
        assert np.isfinite(se_auc).all()

    def test_nan_inputs_and_vectorised(self) -> None:
        n = 100_000
        params = _params(np.full(n, 6.0), np.ones(n), np.ones(n), np.zeros(n))
        cov = np.broadcast_to(np.eye(4) * 0.01, (n, 4, 4)).copy()
        cov[5] = np.nan
        se_ic50, se_auc = errors(params, cov, np.full(n, 0.01), np.full(n, 30.0))
        assert np.isnan(se_ic50[5]) and np.isnan(se_auc[5])
        assert np.isfinite(np.delete(se_ic50, 5)).all()


class TestCovariance:
    def _inputs(self):
        errs = _params([0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8])
        pairs = {
            (a, b): np.array([i + 1.0, i + 2.0])
            for i, (a, b) in enumerate(
                (PARAMETER_ORDER[x], PARAMETER_ORDER[y]) for x in range(4) for y in range(x + 1, 4)
            )
        }
        return errs, pairs

    def test_symmetric_with_squared_errors_on_the_diagonal(self) -> None:
        errs, pairs = self._inputs()
        cov = covariance(errs, pairs)
        assert cov.shape == (2, 4, 4)
        np.testing.assert_array_equal(cov, cov.transpose(0, 2, 1))
        np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), np.stack(errs, axis=1) ** 2)
        np.testing.assert_array_equal(cov[:, 0, 1], pairs[("pec50", "slope")])
        np.testing.assert_array_equal(cov[:, 2, 3], pairs[("front", "back")])

    def test_missing_pair_raises(self) -> None:
        errs, pairs = self._inputs()
        del pairs[("slope", "back")]
        with pytest.raises(ValueError, match="slope"):
            covariance(errs, pairs)


def test_auc_equals_curvecurators_curve_auc_over_the_tested_range() -> None:
    """CurveCurator integrates over the finite x only (its zero-concentration control sits at -inf and drops out)."""
    rng = np.random.default_rng(0)
    conc = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
    rows = []
    truth = [(6.0, 1.0, 1.0, 0.1), (5.0, 1.5, 0.95, 0.3), (7.0, 0.8, 1.0, 0.05)]
    for i, (pec50, slope, front, back) in enumerate(truth):
        y = (front - back) / (1 + 10 ** (slope * (np.log10(conc * 1e-6) + pec50))) + back
        y = y + rng.normal(0, 0.02, len(conc))
        rows += [(f"S{i}", "D", c, 1000.0 * v) for c, v in zip(conc, y, strict=True)]
    adata = curate(pd.DataFrame(rows, columns=["sample", "drug", "concentration", "intensity"]), fit_speed="fast")

    def layer(name: str) -> np.ndarray:
        return np.asarray(adata.layers[name], dtype=float).ravel()

    params = CurveParams(np.asarray(adata.X, dtype=float).ravel(), layer("slope"), layer("front"), layer("back"))
    n = len(params.slope)
    got = auc(params, np.full(n, conc.min()), np.full(n, conc.max()))
    np.testing.assert_allclose(got, layer("AUC"), rtol=1e-5)
