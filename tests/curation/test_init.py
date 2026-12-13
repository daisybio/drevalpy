"""End-to-end tests for the drevalpy.curation package surface (``curate`` wires the private stages)."""

from __future__ import annotations

import anndata
import numpy as np
import pandas as pd
import pytest

import drevalpy.curation as curation
from drevalpy.curation import curate
from drevalpy.curation._curvecurator import Status
from drevalpy.curation._metrics import build_anndata
from drevalpy.curation._replicate_fits import POOLED, REPLICATE
from drevalpy.data import add_harmonized_auc
from drevalpy.errors import InvalidInputError
from tests._barrel_surface import DeclaredSurface
from tests.curation._helpers import build_concentration_response_df, build_replicated_wells, fit_table


class TestCurationSurface(DeclaredSurface):
    barrel = curation
    origins = {
        "collect": "drevalpy.curation._plan",
        "fit_chunk": "drevalpy.curation._plan",
        "plan": "drevalpy.curation._plan",
    }
    unpinned_names = ("curate",)
    callable_names = ("collect", "curate", "fit_chunk", "plan")


class TestFitOptionValidation:
    def test_an_unsupported_speed_is_rejected_before_any_fitting(self, concentration_response_df: pd.DataFrame) -> None:
        with pytest.raises(InvalidInputError, match=r"fit_speed='turbo'.*'fast', 'standard', 'exhaustive'"):
            curate(concentration_response_df, max_workers=1, fit_speed="turbo")


@pytest.mark.slow
class TestCurate:
    def test_returns_samples_by_drugs_anndata_with_finite_sigmoid_values(self, curated_adata: anndata.AnnData) -> None:
        assert isinstance(curated_adata, anndata.AnnData)
        assert curated_adata.shape == (3, 2)
        assert curated_adata.obs_names.tolist() == ["CL_A", "CL_B", "CL_C"]
        assert curated_adata.var_names.tolist() == ["DrugX", "DrugY"]
        assert np.isfinite(curated_adata[:, "DrugX"].X).all()

    def test_the_derived_quality_and_error_layers_reach_the_caller_shaped_like_x(
        self, curated_adata: anndata.AnnData
    ) -> None:
        expected = {"EC50", "IC50", "LN_IC50", "AUC", "R2", "regulation"}
        expected |= {"pec50_error", "slope_error", "front_error", "back_error"}

        assert expected <= set(curated_adata.layers)
        for name, layer in curated_adata.layers.items():
            assert layer.shape == curated_adata.shape, name

    def test_native_identifiers_survive_as_strings_without_changing_a_fit(self, curated_adata: anndata.AnnData) -> None:
        native = build_concentration_response_df()
        native["sample"] = native["sample"].map({"CL_A": "ACH-1", "CL_B": "SIDM00400", "CL_C": "2004"})
        native["drug"] = native["drug"].map({"DrugX": "DRUG_1047", "DrugY": "BRD-K02251932"})

        relabelled = curate(native, max_workers=1, fit_speed="fast")

        assert set(relabelled.obs_names) == {"ACH-1", "SIDM00400", "2004"}
        assert set(relabelled.var_names) == {"DRUG_1047", "BRD-K02251932"}
        renamed = relabelled[["ACH-1", "SIDM00400", "2004"], ["DRUG_1047", "BRD-K02251932"]]
        np.testing.assert_array_equal(renamed.X, curated_adata.X)

    def test_curate_is_exactly_series_fit_and_build(
        self, curated_adata: anndata.AnnData, concentration_response_df: pd.DataFrame
    ) -> None:
        from drevalpy.curation._series import number_series

        viability, series = number_series(concentration_response_df, min_concentrations=4)
        fits = fit_table(viability)
        from drevalpy.curation._plan import _with_composition

        fits = _with_composition(fits, series)
        composed = build_anndata(fits.drop(columns="status"))
        add_harmonized_auc(composed)

        np.testing.assert_array_equal(composed.X, curated_adata.X)
        assert set(composed.layers) == set(curated_adata.layers)
        for name in curated_adata.layers.keys():
            np.testing.assert_array_equal(composed.layers[name], curated_adata.layers[name], err_msg=name)

    def test_no_replicate_fits_table_unless_asked_for(self, curated_adata: anndata.AnnData) -> None:
        assert "replicate_fits" not in curated_adata.uns

    def test_curate_adds_the_harmonized_auc_over_each_drugs_median_range(self, curated_adata: anndata.AnnData) -> None:
        low = np.nanmedian(np.asarray(curated_adata.layers["min_concentration"]), axis=0)
        high = np.nanmedian(np.asarray(curated_adata.layers["max_concentration"]), axis=0)

        np.testing.assert_allclose(curated_adata.var["auc_harmonized_low"], low, rtol=1e-6)
        np.testing.assert_allclose(curated_adata.var["auc_harmonized_high"], high, rtol=1e-6)
        measured = ~np.isnan(np.asarray(curated_adata.X))
        for name in ("AUC_harmonized", "AUC_harmonized_error"):
            assert np.isfinite(np.asarray(curated_adata.layers[name])[measured]).all(), name


class TestColumnValidation:
    @pytest.mark.parametrize(
        ("drop", "extra", "metadata", "match"),
        [
            ("intensity", {}, (), r"Missing column\(s\): \['intensity'\]"),
            (None, {}, ("colour",), r"Missing column\(s\): \['colour'\]"),
            (None, {"colour": 1}, (), "Unexpected column"),
            (None, {"replicate": 1}, ("replicate",), "clash"),
            (None, {"Eligible": True}, ("Eligible",), "clash"),
            (None, {"Colour": 1, "colour": 2}, ("Colour", "colour"), "not distinct"),
        ],
        ids=["required", "metadata", "unexpected", "known-as-metadata", "output-name", "case-duplicate"],
    )
    def test_a_table_curate_cannot_read_is_rejected_before_any_fitting(
        self, concentration_response_df: pd.DataFrame, drop: str | None, extra: dict, metadata: tuple, match: str
    ) -> None:
        df = concentration_response_df.drop(columns=[drop] if drop else []).assign(**extra)

        with pytest.raises(InvalidInputError, match=match):
            curate(df, metadata=metadata, max_workers=1, fit_speed="fast")

    def test_a_label_with_the_curvecurator_separator_is_rejected(self, concentration_response_df: pd.DataFrame) -> None:
        concentration_response_df.loc[0, "sample"] = "A|B"

        with pytest.raises(InvalidInputError, match="contain '\\|'"):
            curate(concentration_response_df, max_workers=1, fit_speed="fast")


@pytest.mark.slow
class TestReplicateFits:
    @pytest.fixture(scope="class")
    def curated(self) -> anndata.AnnData:
        return curate(
            build_replicated_wells(), replicate_fits=True, metadata=("plate_date",), max_workers=1, fit_speed="fast"
        )

    def test_the_table_is_keyed_like_the_anndata(self, curated: anndata.AnnData) -> None:
        table = curated.uns["replicate_fits"]

        assert set(table["sample_id"]) <= set(curated.obs_names)
        assert set(table["pubchem_id"]) <= set(curated.var_names)
        assert (table["sample_id"].astype(str) == table["native_sample"].astype(str)).all()

    def test_the_hierarchy_is_numbered_per_pair(self, curated: anndata.AnnData) -> None:
        table = curated.uns["replicate_fits"]
        pair = table[(table["native_sample"] == "CL_A") & (table["native_drug"] == "DrugX")]

        assert pair[["replicate", "biological_replicate", "technical_replicate"]].values.tolist() == [
            [0, 0, 0],
            [1, 0, 1],
            [2, 1, 0],
            [3, 1, 1],
        ]
        assert pair["culture"].astype(str).tolist() == ["day1", "day1", "day2", "day2"]
        assert set(pair["source"]) == {REPLICATE}
        assert set(pair["status"]) == {Status.FITTED}
        assert np.isfinite(pair["pEC50"]).all()

    def test_a_pair_with_one_fittable_series_carries_the_pooled_fit(self, curated: anndata.AnnData) -> None:
        table = curated.uns["replicate_fits"]
        pair = table[(table["native_sample"] == "CL_B") & (table["native_drug"] == "DrugX")]

        fittable = pair[pair["status"] != Status.TOO_FEW_DOSES]
        assert fittable["source"].astype(str).tolist() == [POOLED]
        assert fittable["pEC50"].iloc[0] == pytest.approx(float(np.asarray(curated["CL_B", "DrugX"].X)[0, 0]))
        short = pair[pair["status"] == Status.TOO_FEW_DOSES]
        assert short["n_doses"].tolist() == [2]
        assert short["pEC50"].isna().all()

    def test_a_pooled_row_has_the_harmonized_auc_of_its_pooled_curve(self, curated: anndata.AnnData) -> None:
        table = curated.uns["replicate_fits"]
        row = table[(table["native_sample"] == "CL_B") & (table["source"] == POOLED)].iloc[0]
        layer = np.asarray(curated[str(row["sample_id"]), str(row["pubchem_id"])].layers["AUC_harmonized"])[0, 0]

        assert np.isfinite(layer)
        assert row["AUC_harmonized"] == pytest.approx(float(layer), rel=1e-5)
        replicate = table[table["source"] == REPLICATE]
        assert np.isfinite(replicate.loc[replicate["status"] == Status.FITTED, "AUC_harmonized_error"]).all()

    def test_metadata_is_kept_per_series_lowercased(self, curated: anndata.AnnData) -> None:
        table = curated.uns["replicate_fits"]

        assert "plate_date" in table.columns
        assert set(table["plate_date"].astype(str)) == {"2020-01-01", "2020-01-02"}

    def test_the_pooled_fit_is_the_same_with_and_without_replicate_fits(self, curated: anndata.AnnData) -> None:
        plain = curate(build_replicated_wells(), metadata=("plate_date",), max_workers=1, fit_speed="fast")

        np.testing.assert_array_equal(plain.X, curated.X)

    def test_the_table_survives_an_h5ad_round_trip(self, curated: anndata.AnnData, tmp_path) -> None:
        path = tmp_path / "curves.h5ad"
        curated.write_h5ad(path)

        table = anndata.read_h5ad(path).uns["replicate_fits"]

        pd.testing.assert_frame_equal(table, curated.uns["replicate_fits"], check_categorical=False)
