"""Tests for drevalpy.curation._metrics: the metrics read from CurveCurator's output and the AnnData builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drevalpy.curation._metrics import (
    _COLUMN_RENAME,
    COMPOSITION_LAYERS,
    COVARIANCE_COLUMNS,
    DERIVED_METRICS,
    LAYER_METRICS,
    RANGE_METRICS,
    X_MEASURE,
    build_anndata,
    postprocess,
    with_ranges,
)
from drevalpy.data import _logistic


def _make_mock_fitted_df() -> pd.DataFrame:
    """A frame mimicking curve_curator output; columns come from ``_COLUMN_RENAME`` so a new metric fails loudly."""
    values: dict[str, list] = {
        "Name": ["CL_A|DrugX", "CL_B|DrugX", "CL_A|DrugY"],
        "pEC50": [6.0, 5.5, 4.0],
        "Curve Slope": [1.5, 1.2, 0.8],
        "Curve Front": [1.0, 0.95, 1.0],
        "Curve Back": [0.1, 0.15, 0.9],
        "Curve Fold Change": [0.9, 0.8, 0.05],
        "Curve AUC": [0.3, 0.4, 0.9],
        "Curve RMSE": [0.02, 0.03, 0.01],
        "Curve R2": [0.99, 0.98, 0.5],
        "Curve P_Value": [0.001, 0.01, 0.5],
        "Curve Log P_Value": [-3.0, -2.0, -0.3],
        "Curve F_Value": [50.0, 30.0, 2.0],
        "Curve F_Value SAM Corrected": [45.0, 28.0, 1.5],
        "Curve Relevance Score": [0.95, 0.85, 0.1],
        "Curve Regulation": ["down", "down", "not"],
        "Signal Quality": [0.9, 0.85, 0.3],
        "pEC50 Error": [0.05, 0.08, 12.0],
        "Curve Slope Error": [0.1, 0.2, 30.0],
        "Curve Front Error": [0.01, 0.02, 3.0],
        "Curve Back Error": [0.01, 0.03, 4.0],
        "Curve Cov pEC50 Slope": [0.001, 0.002, -1.0],
        "Curve Cov pEC50 Front": [0.0001, 0.0002, 0.5],
        "Curve Cov pEC50 Back": [-0.0001, 0.0001, 0.2],
        "Curve Cov Slope Front": [0.0002, -0.0003, 0.3],
        "Curve Cov Slope Back": [0.0001, 0.0002, -0.4],
        "Curve Cov Front Back": [0.00001, -0.00002, 0.1],
    }
    unset = {*_COLUMN_RENAME, *COVARIANCE_COLUMNS} - set(values)
    assert not unset, f"mock frame is missing renamed column(s): {sorted(unset)}"
    return pd.DataFrame(values)


@pytest.fixture()
def fitted_df() -> pd.DataFrame:
    return _make_mock_fitted_df()


@pytest.fixture()
def metrics(fitted_df: pd.DataFrame) -> pd.DataFrame:
    return postprocess([fitted_df])


class TestColumns:
    def test_labels_derived_and_renamed_metrics_are_present_and_raw_names_are_gone(self, metrics: pd.DataFrame) -> None:
        expected = {"sample", "drug", *DERIVED_METRICS, *_COLUMN_RENAME.values(), *COVARIANCE_COLUMNS.values()}
        assert expected <= set(metrics.columns)
        assert not [column for column in metrics.columns if column.startswith(("Curve ", "Signal "))]
        assert "Name" not in metrics.columns

    def test_each_per_curve_error_survives_under_its_snake_case_name(
        self, fitted_df: pd.DataFrame, metrics: pd.DataFrame
    ) -> None:
        for source, renamed in (
            ("pEC50 Error", "pec50_error"),
            ("Curve Slope Error", "slope_error"),
            ("Curve Front Error", "front_error"),
            ("Curve Back Error", "back_error"),
        ):
            np.testing.assert_allclose(metrics[renamed].to_numpy(), fitted_df[source].to_numpy(), err_msg=renamed)

    def test_a_missing_error_column_is_an_error_not_a_silent_drop(self, fitted_df: pd.DataFrame) -> None:
        with pytest.raises(KeyError, match="pEC50 Error"):
            postprocess([fitted_df.drop(columns=["pEC50 Error"])])

    def test_each_covariance_survives_under_its_snake_case_name(
        self, fitted_df: pd.DataFrame, metrics: pd.DataFrame
    ) -> None:
        for source, renamed in COVARIANCE_COLUMNS.items():
            np.testing.assert_allclose(metrics[renamed].to_numpy(), fitted_df[source].to_numpy(), err_msg=renamed)

    @pytest.mark.parametrize("column", list(COVARIANCE_COLUMNS))
    def test_a_missing_covariance_column_is_an_error_so_an_old_curvecurator_fails(
        self, fitted_df: pd.DataFrame, column: str
    ) -> None:
        with pytest.raises(KeyError, match=column):
            postprocess([fitted_df.drop(columns=[column])])


class TestDerivedMetrics:
    def test_ec50_inverts_pec50_and_ln_ic50_is_the_log_of_ic50(self, metrics: pd.DataFrame) -> None:
        np.testing.assert_allclose(metrics.loc[0, "EC50"], 10 ** (-6.0) * 1e6, rtol=1e-5)
        np.testing.assert_allclose(metrics["LN_IC50"].to_numpy(), np.log(metrics["IC50"].to_numpy()))

    def test_a_curve_with_no_half_maximal_crossing_yields_nan(self, metrics: pd.DataFrame) -> None:
        """``CL_A|DrugY`` has ``back = 0.9``, so the curve never reaches 0.5."""
        assert np.isnan(metrics.loc[2, "IC50"])


class TestLabels:
    def test_the_name_column_is_split_on_the_separator(self, metrics: pd.DataFrame) -> None:
        assert (metrics.loc[0, "sample"], metrics.loc[0, "drug"]) == ("CL_A", "DrugX")

    def test_native_identifiers_survive_unchanged(self) -> None:
        native = _make_mock_fitted_df()
        native["Name"] = ["ACH-000001|DRUG_1047", "SIDM00400|DRUG_1047", "ACH-000001|BRD-K02251932"]

        result = postprocess([native])

        assert result["sample"].tolist() == ["ACH-000001", "SIDM00400", "ACH-000001"]
        assert result["drug"].tolist() == ["DRUG_1047", "DRUG_1047", "BRD-K02251932"]


class TestMultipleGroups:
    def test_groups_are_concatenated_with_a_reset_index_and_the_input_is_not_mutated(
        self, fitted_df: pd.DataFrame
    ) -> None:
        other = fitted_df.copy()
        other["Name"] = ["CL_A|DrugZ", "CL_B|DrugZ", "CL_C|DrugZ"]
        before = fitted_df.columns.tolist()

        result = postprocess([fitted_df, other])

        assert len(result) == 2 * len(fitted_df)
        assert result.index.tolist() == list(range(len(result)))
        assert fitted_df.columns.tolist() == before


def _make_metrics_df() -> pd.DataFrame:
    """A 2 samples x 2 drugs frame with every curve metric."""
    values: dict[str, list] = {
        "sample": ["CL_A", "CL_A", "CL_B", "CL_B"],
        "drug": ["DrugX", "DrugY", "DrugX", "DrugY"],
        X_MEASURE: [6.0, 4.0, 5.5, 3.5],
        "EC50": [1.0, 100.0, 3.16, 316.0],
        "IC50": [0.5, 200.0, 1.5, 500.0],
        "LN_IC50": [-0.69, 5.3, 0.4, 6.2],
        "AUC": [0.3, 0.9, 0.4, 0.95],
        "fold_change": [0.9, 0.05, 0.8, 0.03],
        "slope": [1.5, 0.8, 1.2, 0.5],
        "front": [1.0, 1.0, 0.95, 1.0],
        "back": [0.1, 0.9, 0.15, 0.92],
        "R2": [0.99, 0.5, 0.98, 0.4],
        "RMSE": [0.02, 0.05, 0.03, 0.06],
        "p_value": [0.001, 0.5, 0.01, 0.6],
        "log_p_value": [-3.0, -0.3, -2.0, -0.2],
        "f_value": [50.0, 2.0, 30.0, 1.5],
        "f_value_sam": [45.0, 1.5, 28.0, 1.2],
        "relevance_score": [0.95, 0.1, 0.85, 0.05],
        "signal_quality": [0.9, 0.3, 0.85, 0.25],
        "regulation": ["down", "not", "down", "not"],
        "pec50_error": [0.05, 12.0, 0.08, 15.0],
        "slope_error": [0.1, 30.0, 0.2, 40.0],
        "front_error": [0.01, 3.0, 0.02, 4.0],
        "back_error": [0.01, 4.0, 0.03, 5.0],
        **{name: [0.0001, 0.001, -0.0002, 0.002] for name in COVARIANCE_COLUMNS.values()},
        "min_concentration": [0.001, 0.001, 0.01, 0.01],
        "max_concentration": [10.0, 10.0, 100.0, 100.0],
        "ic50_range": [0.0, 1.0, -1.0, 0.0],
        "ln_ic50_error": [0.1, 0.2, 0.3, 0.4],
        "auc_error": [0.01, 0.02, 0.03, 0.04],
        "n_series": [2.0, 1.0, 3.0, 1.0],
        "n_cultures": [1.0, 1.0, 2.0, np.nan],
        "n_plates": [2.0, 1.0, 3.0, 1.0],
        "n_screens": [np.nan, np.nan, np.nan, np.nan],
    }
    return pd.DataFrame(values)


@pytest.fixture()
def metrics_df() -> pd.DataFrame:
    return _make_metrics_df()


@pytest.fixture()
def adata(metrics_df: pd.DataFrame):
    return build_anndata(metrics_df)


class TestBuildAnndata:
    def test_long_rows_become_a_sorted_samples_by_drugs_matrix(self, adata, metrics_df: pd.DataFrame) -> None:
        assert adata.shape == (2, 2)
        assert list(adata.obs_names) == ["CL_A", "CL_B"]
        assert list(adata.var_names) == ["DrugX", "DrugY"]
        expected = metrics_df.pivot(index="sample", columns="drug", values=X_MEASURE).to_numpy()
        np.testing.assert_allclose(adata.X, expected.astype(np.float32))
        assert adata.X.dtype == np.float32
        assert X_MEASURE not in adata.layers
        assert adata.uns["x_column"] == X_MEASURE

    def test_an_unmeasured_pair_becomes_nan(self, metrics_df: pd.DataFrame) -> None:
        result = build_anndata(metrics_df.drop(index=1))

        assert np.isnan(np.asarray(result.X)[0, 1])

    def test_every_layer_metric_is_a_float32_layer_and_absent_ones_are_skipped(
        self, adata, metrics_df: pd.DataFrame
    ) -> None:
        layers = (*LAYER_METRICS, *COMPOSITION_LAYERS)
        assert set(layers) <= set(adata.layers)
        assert all(adata.layers[metric].dtype == np.float32 for metric in layers)
        assert set(COVARIANCE_COLUMNS.values()) | set(RANGE_METRICS) <= set(LAYER_METRICS)
        assert "AUC" not in build_anndata(metrics_df.drop(columns=["AUC"])).layers

    def test_regulation_is_encoded_numerically_without_mutating_the_input(
        self, adata, metrics_df: pd.DataFrame
    ) -> None:
        assert set(np.unique(adata.layers["regulation"])) == {-1.0, 0.0}
        assert metrics_df["regulation"].tolist() == ["down", "not", "down", "not"]

    def test_per_curve_error_values_round_trip_through_the_pivot(self, metrics_df: pd.DataFrame, adata) -> None:
        for metric in ("pec50_error", "slope_error", "front_error", "back_error"):
            expected = metrics_df.pivot(index="sample", columns="drug", values=metric).to_numpy()

            np.testing.assert_allclose(adata.layers[metric], expected.astype(np.float32), err_msg=metric)
            np.testing.assert_array_equal(np.isnan(adata.layers[metric]), np.isnan(adata.X))


class TestWithRanges:
    @staticmethod
    def _metrics() -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "sample": ["A", "B", "C"],
                "drug": ["d", "d", "d"],
                "pEC50": [6.0, 4.5, np.nan],
                "slope": [1.5, 1.0, np.nan],
                "front": [1.0, 0.95, np.nan],
                "back": [0.1, 0.4, np.nan],
                "pec50_error": [0.05, 0.1, np.nan],
                "slope_error": [0.1, 0.2, np.nan],
                "front_error": [0.01, 0.02, np.nan],
                "back_error": [0.01, 0.03, np.nan],
            }
        )
        for number, name in enumerate(COVARIANCE_COLUMNS.values()):
            frame[name] = [0.001 * (number + 1), -0.0005 * (number + 1), np.nan]
        return frame

    def test_it_matches_the_logistic_module_directly(self) -> None:
        metrics = self._metrics()
        ranges = pd.DataFrame(
            {
                "sample": ["B", "A"],
                "drug": ["d", "d"],
                "min_concentration": [0.1, 0.001],
                "max_concentration": [100.0, 10.0],
            }
        )

        result = with_ranges(metrics, ranges, ["sample", "drug"])

        params = _logistic.CurveParams(*(metrics[c].to_numpy() for c in ("pEC50", "slope", "front", "back")))
        low = np.array([0.001, 0.1, np.nan])
        high = np.array([10.0, 100.0, np.nan])
        errors = _logistic.CurveParams(*(metrics[f"{c}_error"].to_numpy() for c in ("pec50", "slope", "front", "back")))
        order = _logistic.PARAMETER_ORDER
        pairs = {(a, b): metrics[f"cov_{a}_{b}"].to_numpy() for i, a in enumerate(order) for b in order[i + 1 :]}
        ln_error, auc_error = _logistic.errors(params, _logistic.covariance(errors, pairs), low, high)
        np.testing.assert_array_equal(result["min_concentration"], low)
        np.testing.assert_array_equal(result["max_concentration"], high)
        np.testing.assert_array_equal(result["ic50_range"], _logistic.ic50_range(params, low, high))
        np.testing.assert_array_equal(result["ln_ic50_error"], ln_error)
        np.testing.assert_array_equal(result["auc_error"], auc_error)
        assert list(result["sample"]) == ["A", "B", "C"]

    def test_a_curve_without_a_fit_or_a_range_is_nan(self) -> None:
        ranges = pd.DataFrame(
            {"sample": ["A"], "drug": ["d"], "min_concentration": [0.001], "max_concentration": [10.0]}
        )

        result = with_ranges(self._metrics(), ranges, ["sample", "drug"])

        assert np.isfinite(result.loc[0, ["ic50_range", "ln_ic50_error", "auc_error"]].astype(float)).all()
        assert result.loc[1:, ["ic50_range", "auc_error"]].isna().all().all()
        # ln(IC50) and its error do not depend on the range, only on the fit.
        assert np.isfinite(result.loc[1, "ln_ic50_error"])
        assert np.isnan(result.loc[2, "ln_ic50_error"])
        assert set(RANGE_METRICS) <= set(result.columns)
