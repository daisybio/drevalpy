"""Tests for drevalpy.curation._curvecurator: CurveCurator's input, config, normalization and calls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drevalpy.curation._curvecurator import (
    PRE_NORM_SIGNAL_QUALITY,
    config,
    dose_range_groups,
    fit,
    normalize,
    threshold,
)
from tests.curation._helpers import build_normalizable_df

_DOSES = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]


def _raw_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if str(column).startswith("Raw")]


class TestDoseRangeGroups:
    def test_returns_a_wide_frame_with_its_doses_and_replicates(self, dose_response_df: pd.DataFrame) -> None:
        [(wide, doses, n_replicates)] = dose_range_groups(dose_response_df)

        assert len(_raw_columns(wide)) == len(doses)
        assert doses == _DOSES
        assert n_replicates == 1
        assert all(len(name.split("|")) == 2 for name in wide["Name"])

    def test_replicates_are_counted(self, dose_response_df_with_replicates: pd.DataFrame) -> None:
        assert dose_range_groups(dose_response_df_with_replicates)[0][2] == 2

    def test_each_dose_range_is_a_group(self) -> None:
        groups = dose_range_groups(build_normalizable_df())

        assert len(groups) == 2
        assert groups[0][1] != groups[1][1]


class TestConfig:
    def test_forwards_fit_speed_and_fits_by_ols_without_normalization(self) -> None:
        result = config(_DOSES, 1, "fast")

        assert result["Curve Fit"]["type"] == "OLS"
        assert result["Curve Fit"]["speed"] == "fast"
        assert result["Processing"]["normalization"] is False

    @pytest.mark.parametrize(
        ("doses", "expected_max_missing"), [(_DOSES, 1), ([0.0, 0.1, 1.0], 0)], ids=["six-doses", "few-doses"]
    )
    def test_max_missing_scales_with_dose_count(self, doses: list[float], expected_max_missing: int) -> None:
        assert config(doses, 1, "fast")["Processing"]["max_missing"] == expected_max_missing

    def test_experiments_controls_and_curve_curator_defaults(self) -> None:
        result = config(_DOSES + _DOSES, 2, "fast")

        assert len(result["Experiment"]["experiments"]) == 12
        assert len(result["Experiment"]["control_experiment"]) == 2
        assert "Dashboard" in result


@pytest.fixture()
def group() -> tuple[pd.DataFrame, dict]:
    frame, doses, n_replicates = dose_range_groups(build_normalizable_df())[0]
    return frame, config(doses, n_replicates, "fast")


class TestNormalize:
    def test_raw_columns_are_overwritten_and_helper_columns_and_input_are_left_clean(
        self, group: tuple[pd.DataFrame, dict]
    ) -> None:
        df, group_config = group
        raw = _raw_columns(df)
        before = df[raw].to_numpy(copy=True)

        result = normalize(df, group_config)

        assert not np.allclose(result[raw].to_numpy(), before)
        assert not [column for column in result.columns if str(column).startswith("Normalized")]
        np.testing.assert_array_equal(df[raw].to_numpy(), before)
        assert result["Name"].tolist() == df["Name"].tolist()

    def test_pre_normalization_signal_quality_is_carried(self, group: tuple[pd.DataFrame, dict]) -> None:
        df, group_config = group

        result = normalize(df, group_config)

        np.testing.assert_allclose(result[PRE_NORM_SIGNAL_QUALITY].to_numpy(), np.log2(df["Raw 0"].to_numpy()))

    def test_factors_depend_on_the_rows_but_not_their_order(self, group: tuple[pd.DataFrame, dict]) -> None:
        df, group_config = group
        raw = _raw_columns(df)

        whole = normalize(df, group_config).set_index("Name")[raw]
        shuffled = normalize(df.iloc[::-1].reset_index(drop=True), group_config).set_index("Name")[raw]
        half = normalize(df.iloc[:3].reset_index(drop=True), group_config).set_index("Name")[raw]

        np.testing.assert_allclose(whole.to_numpy(), shuffled.loc[whole.index].to_numpy())
        assert not np.allclose(whole.loc[half.index].to_numpy(), half.to_numpy())


def _pipeline_returns(monkeypatch: pytest.MonkeyPatch, outcome: pd.DataFrame | BaseException) -> None:
    def run_pipeline(frame: pd.DataFrame, group_config: dict) -> pd.DataFrame:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("curve_curator.quantification.run_pipeline", run_pipeline)


class TestFit:
    _FRAME = pd.DataFrame({"Name": ["a|b"]})

    def test_a_bare_exit_means_no_curve_is_left_and_gives_an_empty_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _pipeline_returns(monkeypatch, SystemExit(None))

        assert fit(self._FRAME, config(_DOSES, 1, "fast")).empty

    @pytest.mark.parametrize("code", [-1, 0])
    def test_an_exit_code_is_a_failure(self, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
        _pipeline_returns(monkeypatch, SystemExit(code))

        with pytest.raises(RuntimeError, match=f"exited with code {code}") as info:
            fit(self._FRAME, config(_DOSES, 1, "fast"))

        assert isinstance(info.value.__cause__, SystemExit)

    def test_the_carried_signal_quality_replaces_the_post_normalization_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _pipeline_returns(
            monkeypatch, pd.DataFrame({"Signal Quality": [0.0, 0.0], PRE_NORM_SIGNAL_QUALITY: [3.0, 4.0]})
        )

        result = fit(self._FRAME, config(_DOSES, 1, "fast"))

        assert result.columns.tolist() == ["Signal Quality"]
        assert result["Signal Quality"].tolist() == [3.0, 4.0]


@pytest.mark.slow
class TestThreshold:
    @pytest.fixture(scope="class")
    def fitted(self) -> tuple[pd.DataFrame, dict]:
        frame, doses, n_replicates = dose_range_groups(build_normalizable_df())[0]
        group_config = config(doses, n_replicates, "fast")
        return fit(frame, group_config), group_config

    def test_keeps_every_curve_and_adds_the_columns_the_metrics_read(self, fitted: tuple[pd.DataFrame, dict]) -> None:
        frame, group_config = fitted

        result = threshold(frame.copy(), group_config)

        assert result["Name"].tolist() == frame["Name"].tolist()
        assert {"pEC50", "Curve Slope", "Curve Front", "Curve Back", "Curve AUC"} <= set(result.columns)
        assert {"pEC50 Error", "Curve Slope Error", "Curve Front Error", "Curve Back Error"} <= set(result.columns)
        assert {"Curve Relevance Score", "Curve Regulation"} <= set(result.columns)

    def test_too_few_curves_for_thresholding_leave_the_sam_columns_nan(
        self, fitted: tuple[pd.DataFrame, dict], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def too_few(df: pd.DataFrame, group_config: dict) -> pd.DataFrame:
            raise ValueError("Too few curves: less than the number of model parameters")

        monkeypatch.setattr("curve_curator.thresholding.apply_significance_thresholds", too_few)
        frame, group_config = fitted

        result = threshold(frame.copy(), group_config)

        assert result["pEC50"].notna().all()
        for column in ("Curve F_Value SAM Corrected", "Curve Relevance Score", "Curve Regulation"):
            assert result[column].isna().all()

    def test_any_other_thresholding_error_propagates(
        self, fitted: tuple[pd.DataFrame, dict], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(df: pd.DataFrame, group_config: dict) -> pd.DataFrame:
            raise ValueError("something else")

        monkeypatch.setattr("curve_curator.thresholding.apply_significance_thresholds", broken)
        frame, group_config = fitted

        with pytest.raises(ValueError, match="something else"):
            threshold(frame.copy(), group_config)
