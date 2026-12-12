"""Tests for drevalpy.curation._plan: the chunks, their fits and the assembled result."""

from __future__ import annotations

import anndata
import numpy as np
import pandas as pd
import pytest

from drevalpy.curation import collect, curate, fit_chunk, plan
from drevalpy.curation._curvecurator import PRE_NORM_SIGNAL_QUALITY, STATUS_COLUMN, FitSpeed, Status
from drevalpy.curation._metrics import COMPOSITION_LAYERS, COVARIANCE_COLUMNS, RANGE_METRICS
from drevalpy.curation._plan import Plan, _with_composition, split
from drevalpy.curation._replicate_fits import POOLED, REPLICATE
from drevalpy.data import _logistic
from drevalpy.data._logistic import CurveParams
from drevalpy.errors import InvalidInputError
from tests.curation._helpers import (
    build_concentration_response_df,
    build_normalizable_df,
    build_replicated_wells,
    fit_table,
)


def _viability(n_pairs: int = 6) -> pd.DataFrame:
    """Long viability table: noisy curves for ``n_pairs`` pairs."""
    rng = np.random.default_rng(0)
    rows = []
    for pair in range(n_pairs):
        ec50 = 10 ** rng.uniform(-2, 1)
        for concentration in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
            response = 1 / (1 + (concentration / ec50) ** 1.5) + rng.normal(0, 0.02)
            rows.append(
                {"sample": f"CL{pair}", "drug": f"D{pair % 2}", "concentration": concentration, "intensity": response}
            )
    return pd.DataFrame(rows)


def _two_groups() -> pd.DataFrame:
    """DrugY tops out two decades above DrugX, giving two concentration-range groups."""
    frame = _viability(4)
    frame.loc[(frame["drug"] == "D1") & (frame["concentration"] == 10.0), "concentration"] = 100.0
    return frame


def _plan(max_chunk_size: int = 2000) -> Plan:
    return plan(
        build_replicated_wells(),
        replicate_fits=True,
        metadata=("plate_date",),
        fit_speed="fast",
        max_chunk_size=max_chunk_size,
    )


class TestPlan:
    def test_the_replicate_fit_has_its_own_chunks(self) -> None:
        work = _plan(max_chunk_size=1)

        assert {chunk.attrs["fit"] for chunk in work.chunks.values()} == {POOLED, REPLICATE}
        assert all(len(chunk) == 1 for chunk in work.chunks.values())
        assert work.series is not None

    def test_without_replicate_fits_there_is_only_the_pooled_fit_but_still_the_series_table(self) -> None:
        work = plan(build_concentration_response_df(), fit_speed="fast")

        assert {chunk.attrs["fit"] for chunk in work.chunks.values()} == {POOLED}
        assert len(work.series) == 6
        assert work.series["eligible"].all()

    @pytest.mark.parametrize("replicate_fits", [False, True])
    def test_a_saved_plan_loads_with_its_chunks_attrs_and_series(self, tmp_path, replicate_fits: bool) -> None:
        work = plan(build_replicated_wells(), replicate_fits=replicate_fits, metadata=("plate_date",), fit_speed="fast")

        work.save(tmp_path / "plan")
        loaded = Plan.load(tmp_path / "plan")

        assert list(loaded.chunks) == list(work.chunks)
        for name, chunk in work.chunks.items():
            pd.testing.assert_frame_equal(loaded.chunks[name], chunk.rename(columns=str))
            assert loaded.chunks[name].attrs == chunk.attrs
        pd.testing.assert_frame_equal(loaded.series, work.series)
        assert loaded.series.attrs == work.series.attrs

    def test_a_directory_without_a_series_table_is_not_a_plan(self, tmp_path) -> None:
        plan(build_concentration_response_df(), fit_speed="fast").save(tmp_path / "plan")
        (tmp_path / "plan" / "series.parquet").unlink()

        with pytest.raises(InvalidInputError, match="series.parquet"):
            Plan.load(tmp_path / "plan")

    def test_a_missing_fit_is_named(self) -> None:
        with pytest.raises(InvalidInputError, match="pooled-00000"):
            collect(_plan(), {})


class TestComposition:
    @staticmethod
    def _series() -> pd.DataFrame:
        """Pair (c, d): three eligible series of two cultures and one plate, no screen, plus a short one."""
        return pd.DataFrame(
            {
                "native_sample": ["c"] * 4 + ["x"],
                "native_drug": ["d"] * 4 + ["d"],
                "series_key": ["a", "b", "a", "z", "a"],
                "screen": [None] * 5,
                "culture": ["u1", "u1", "u2", "u9", None],
                "plate": ["p"] * 5,
                "min_concentration": [0.01, 0.001, 0.1, 0.0001, 1.0],
                "max_concentration": [10.0, 5.0, 100.0, 1000.0, 2.0],
                "eligible": [True, True, True, False, True],
            }
        )

    @staticmethod
    def _pooled(*samples: str) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "sample": samples,
                "drug": "d",
                "pEC50": 6.0,
                "slope": 1.5,
                "front": 1.0,
                "back": 0.1,
                "pec50_error": 0.05,
                "slope_error": 0.1,
                "front_error": 0.01,
                "back_error": 0.01,
            }
        )
        for name in COVARIANCE_COLUMNS.values():
            frame[name] = 0.0001
        return frame

    def test_counts_and_range_come_from_the_eligible_series_only(self) -> None:
        result = _with_composition(self._pooled("c", "x"), self._series())

        assert result["min_concentration"].tolist() == [0.001, 1.0]
        assert result["max_concentration"].tolist() == [100.0, 2.0]
        assert result["n_series"].tolist() == [3, 1]
        assert result["n_plates"].tolist() == [1, 1]

    def test_a_level_no_series_records_is_nan(self) -> None:
        result = _with_composition(self._pooled("c", "x"), self._series())

        assert result["n_cultures"].tolist()[0] == 2
        assert np.isnan(result["n_cultures"].tolist()[1])
        assert result["n_screens"].isna().all()

    def test_the_range_metrics_use_the_pooled_range(self) -> None:
        pooled = self._pooled("c")

        result = _with_composition(pooled, self._series())

        params = CurveParams(*(pooled[c].to_numpy() for c in ("pEC50", "slope", "front", "back")))
        np.testing.assert_array_equal(
            result["ic50_range"], _logistic.ic50_range(params, np.array([0.001]), np.array([100.0]))
        )


class TestSplit:
    def test_an_empty_table_has_no_chunks(self) -> None:
        assert split(_viability().iloc[:0], POOLED, FitSpeed.FAST, False, 2000) == {}

    def test_chunks_partition_the_curves_restart_their_index_and_carry_their_group_and_options(self) -> None:
        chunks = split(_viability(5), REPLICATE, FitSpeed.FAST, False, 2)

        assert list(chunks) == ["replicate-00000", "replicate-00001", "replicate-00002"]
        assert [chunk.index.tolist() for chunk in chunks.values()] == [[0, 1], [0, 1], [0]]
        assert chunks["replicate-00000"].attrs == {
            "fit": REPLICATE,
            "group": 0,
            "concentrations": [0.0, 0.001, 0.01, 0.1, 1.0, 10.0],
            "n_replicates": 1,
            "fit_speed": "fast",
        }

    def test_each_concentration_range_group_has_its_concentrations_and_index(self) -> None:
        first, second = split(_two_groups(), POOLED, FitSpeed.FAST, False, 2000).values()

        assert (first.attrs["group"], second.attrs["group"]) == (0, 1)
        assert first.attrs["concentrations"] != second.attrs["concentrations"]

    def test_chunks_are_prenormalized_when_the_group_is_normalized(self) -> None:
        normalized = split(build_normalizable_df(), POOLED, FitSpeed.FAST, True, 2)
        plain = split(build_normalizable_df(), POOLED, FitSpeed.FAST, False, 2)

        assert all(PRE_NORM_SIGNAL_QUALITY in chunk.columns for chunk in normalized.values())
        assert all(PRE_NORM_SIGNAL_QUALITY not in chunk.columns for chunk in plain.values())
        assert [len(chunk) for chunk in normalized.values()] == [len(chunk) for chunk in plain.values()]


@pytest.mark.slow
def test_fit_chunk_returns_one_row_per_curve() -> None:
    [chunk] = split(_viability(), POOLED, FitSpeed.FAST, False, 2000).values()

    assert len(fit_chunk(chunk)) == len(chunk)


@pytest.mark.slow
def test_the_result_does_not_depend_on_the_chunk_size() -> None:
    pd.testing.assert_frame_equal(fit_table(_viability()), fit_table(_viability(), max_chunk_size=2))


@pytest.mark.slow
def test_collect_adds_the_composition_and_range_layers_of_the_pooled_curves() -> None:
    work = plan(build_replicated_wells(), metadata=("plate_date",), fit_speed="fast")
    result = collect(work, {name: fit_chunk(chunk) for name, chunk in work.chunks.items()})

    for layer in (*COMPOSITION_LAYERS, *RANGE_METRICS):
        assert result.layers[layer].dtype == np.float32
    drug_x, drug_y = result.var_names.get_loc("DrugX"), result.var_names.get_loc("DrugY")
    cl_a, cl_b = result.obs_names.get_loc("CL_A"), result.obs_names.get_loc("CL_B")
    assert result.layers["n_series"][cl_a, drug_x] == 4
    assert result.layers["n_cultures"][cl_a, drug_x] == 2
    assert result.layers["n_series"][cl_b, drug_x] == 1
    assert result.layers["n_cultures"][cl_b, drug_x] == 1
    assert np.isnan(result.layers["n_plates"]).all()
    assert np.isnan(result.layers["n_screens"]).all()
    assert result.layers["min_concentration"][cl_a, drug_x] == pytest.approx(0.001)
    assert result.layers["max_concentration"][cl_a, drug_x] == pytest.approx(10.0)
    assert np.isnan(result.layers["n_series"][cl_b, drug_y])
    assert result.layers["ic50_range"][cl_a, drug_x] in {-1.0, 0.0, 1.0}


@pytest.mark.slow
class TestCombineStatus:
    def test_every_attempted_curve_of_every_group_has_a_fitted_row(self) -> None:
        fits = fit_table(_two_groups())

        assert sorted(fits["sample"]) == ["CL0", "CL1", "CL2", "CL3"]
        assert set(fits[STATUS_COLUMN]) == {Status.FITTED}
        assert {"pEC50", "AUC", "signal_quality"} <= set(fits.columns)

    def test_a_curve_curvecurator_drops_comes_back_as_failed_with_nan_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from curve_curator import quantification

        real = quantification.run_pipeline

        def drops_cl0(chunk_df: pd.DataFrame, config: dict) -> pd.DataFrame:
            result = real(chunk_df, config)
            return result[~result["Name"].str.startswith("CL0|")]

        monkeypatch.setattr("curve_curator.quantification.run_pipeline", drops_cl0)
        fits = fit_table(_viability())

        failed = fits[fits[STATUS_COLUMN] == Status.FIT_FAILED]
        assert failed["sample"].tolist() == ["CL0"]
        assert failed["pEC50"].isna().all()

    def test_a_group_whose_every_curve_is_dropped_gives_failed_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from curve_curator import quantification

        real = quantification.run_pipeline

        def no_curve_left_of_d1(chunk_df: pd.DataFrame, config: dict) -> pd.DataFrame:
            if chunk_df["Name"].str.endswith("|D1").all():
                raise SystemExit
            return real(chunk_df, config)

        monkeypatch.setattr("curve_curator.quantification.run_pipeline", no_curve_left_of_d1)
        fits = fit_table(_two_groups()).set_index("drug")[STATUS_COLUMN]

        assert set(fits.loc["D0"]) == {Status.FITTED}
        assert set(fits.loc["D1"]) == {Status.FIT_FAILED}

    def test_an_empty_table_gives_an_empty_result(self) -> None:
        fits = fit_table(_viability().iloc[:0])

        assert fits.empty
        assert list(fits.columns) == ["sample", "drug", STATUS_COLUMN]


@pytest.mark.slow
def test_the_steps_assemble_the_anndata_curate_returns() -> None:
    work = _plan(max_chunk_size=2)
    assert len(work.chunks) > 2

    result = collect(work, {name: fit_chunk(chunk) for name, chunk in work.chunks.items()})

    expected = curate(
        build_replicated_wells(), replicate_fits=True, metadata=("plate_date",), fit_speed="fast", max_workers=1
    )
    assert list(result.obs_names) == list(expected.obs_names)
    np.testing.assert_array_equal(result.X, expected.X)
    assert result.layers.keys() == expected.layers.keys()
    for name in expected.layers.keys():
        np.testing.assert_array_equal(result.layers[name], expected.layers[name], err_msg=name)
    pd.testing.assert_frame_equal(result.uns["replicate_fits"], expected.uns["replicate_fits"])


@pytest.mark.slow
class TestNormalizedFitIsCoreCountIndependent:
    """Regression: ``normalize=True`` used to run per parallel chunk, so output depended on the worker count."""

    @staticmethod
    def _curate(*, max_workers: int, normalize: bool) -> anndata.AnnData:
        return curate(build_normalizable_df(), max_workers=max_workers, normalize=normalize, fit_speed="fast")

    def test_serial_and_pooled_fits_are_identical(self) -> None:
        serial = self._curate(max_workers=1, normalize=True)
        pooled = self._curate(max_workers=4, normalize=True)

        assert serial.obs_names.tolist() == pooled.obs_names.tolist()
        assert serial.var_names.tolist() == pooled.var_names.tolist()
        np.testing.assert_array_equal(serial.X, pooled.X)
        assert set(serial.layers) == set(pooled.layers)
        for name in serial.layers.keys():
            np.testing.assert_array_equal(serial.layers[name], pooled.layers[name], err_msg=name)

    def test_normalization_changes_the_result_but_signal_quality_reflects_the_raw_controls(self) -> None:
        normalized = self._curate(max_workers=1, normalize=True)
        plain = self._curate(max_workers=1, normalize=False)

        assert not np.allclose(normalized.X, plain.X, equal_nan=True)
        np.testing.assert_allclose(normalized.layers["signal_quality"], plain.layers["signal_quality"])
