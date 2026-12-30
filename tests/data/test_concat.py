"""Tests for :mod:`drevalpy.data._concat`, the ``drevalpy.data.concat`` entry point."""

from __future__ import annotations

import logging

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
from upath import UPath

import drevalpy
from drevalpy.data._concat import concat
from drevalpy.data._replicate_fits import KEY, SAMPLE_COLUMN
from drevalpy.errors import InvalidInputError
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.dataset._mudata import no_pull_on_update
from tests.data._replicate_fits_table import fits_table
from tests.synthetic import make_randomization

pytestmark = pytest.mark.slow

FEW = [f"FEATURE{i:04d}" for i in range(6)]
MANY = [f"FEATURE{i:04d}" for i in range(10)]


def _first() -> Dataset:
    return drevalpy.synthetic(name="FIRST", n_samples=10, n_drugs=4, feature_names=MANY, seed=1)


def _second() -> Dataset:
    return drevalpy.synthetic(name="SECOND", n_samples=8, n_drugs=6, feature_names=MANY, seed=2)


def _rebuilt(dataset: Dataset, **extra: ad.AnnData) -> Dataset:
    with no_pull_on_update():
        mdata = md.MuData({**dataset.mdata.mod, **extra})
    mdata.obs = dataset.mdata.obs.reindex(mdata.obs_names)
    return Dataset(mdata, name=dataset.name)


def _extra_response(dataset: Dataset, seed: int = 0) -> ad.AnnData:
    source = dataset.response
    extra = ad.AnnData(
        X=np.asarray(source.X) + seed,
        obs=pd.DataFrame(index=source.obs_names),
        var=pd.DataFrame(index=source.var_names),
        uns={"x_column": "pEC50", "rr_seed": seed},
    )
    extra.layers["LN_IC50"] = np.asarray(source.layers["LN_IC50"])
    return extra


def test_rows_are_prefixed_in_input_order_and_obs_gains_study_and_source_id() -> None:
    result = concat([_first(), _second()])

    ids = list(result.sample_ids)
    obs = result.mdata.obs
    assert len(ids) == 18
    assert ids[:2] == ["FIRST::SYNTH-000", "FIRST::SYNTH-001"]
    assert ids[10] == "SECOND::SYNTH-000"
    assert isinstance(obs["study"].dtype, pd.CategoricalDtype)
    assert list(obs["study"].cat.categories) == ["FIRST", "SECOND"]
    assert obs.loc["SECOND::SYNTH-003", "study"] == "SECOND"
    assert obs.loc["SECOND::SYNTH-003", "source_sample_id"] == "SYNTH-003"
    assert obs.loc["FIRST::SYNTH-003", "tissue"] == _first().sample_meta.loc["SYNTH-003", "tissue"]
    studies = result.sample_column("study", np.array(["FIRST::SYNTH-001", "SECOND::SYNTH-001", "missing"]))
    assert list(studies[:2]) == ["FIRST", "SECOND"]
    assert studies[2] != studies[2]


def test_obs_columns_are_the_union() -> None:
    first, second = _first(), _second()
    first.mdata.obs["only_first"] = 1.0
    second.mdata.obs["only_second"] = "x"

    obs = concat([first, second]).mdata.obs

    assert {"tissue", "only_first", "only_second", "study", "source_sample_id"} <= set(obs.columns)
    assert np.isnan(obs.loc["SECOND::SYNTH-000", "only_first"])
    assert obs.loc["FIRST::SYNTH-000", "only_first"] == 1.0


def test_name_defaults_to_the_joined_input_names_or_the_argument() -> None:
    assert concat([_first(), _second()]).name == "FIRST+SECOND"
    named = concat([_first(), _second()], name="BOTH")
    assert named.name == "BOTH"
    assert named.mdata.uns["dataset_name"] == "BOTH"


def test_view_rows_are_stacked_with_prefixed_names() -> None:
    first, second = _first(), _second()

    view = concat([first, second]).mdata.mod["gene_expression"]

    assert list(view.obs_names) == [f"FIRST::{i}" for i in first.sample_ids] + [
        f"SECOND::{i}" for i in second.sample_ids
    ]
    assert list(view.var_names) == MANY
    np.testing.assert_array_equal(np.asarray(view.X)[:10], np.asarray(first.mdata.mod["gene_expression"].X))
    np.testing.assert_array_equal(np.asarray(view.X)[10:], np.asarray(second.mdata.mod["gene_expression"].X))


def test_exact_join_rejects_different_feature_names_and_orders() -> None:
    fewer = drevalpy.synthetic(name="SECOND", n_samples=8, feature_names=FEW)
    reversed_ = drevalpy.synthetic(name="SECOND", n_samples=8, feature_names=MANY[::-1])

    with pytest.raises(ValueError, match=r"View 'gene_expression'.*4 features of FIRST missing in SECOND") as error:
        concat([_first(), fewer])
    with pytest.raises(InvalidInputError, match="different order"):
        concat([_first(), reversed_])

    assert "FEATURE0006" in str(error.value)


def test_inner_join_keeps_the_shared_features_in_the_first_inputs_order_or_raises_without_any() -> None:
    first = drevalpy.synthetic(name="FIRST", n_samples=8, feature_names=MANY)
    second = drevalpy.synthetic(name="SECOND", n_samples=8, feature_names=["FEATURE0007", "FEATURE0002", "OTHER"])
    disjoint = drevalpy.synthetic(name="SECOND", n_samples=8, feature_names=["A", "B"])

    view = concat([first, second], join="inner").mdata.mod["gene_expression"]

    assert list(view.var_names) == ["FEATURE0002", "FEATURE0007"]
    expected = second.mdata.mod["gene_expression"][:, ["FEATURE0002", "FEATURE0007"]].X
    np.testing.assert_array_equal(np.asarray(view.X)[8:], np.asarray(expected))
    with pytest.raises(ValueError, match="no feature names shared"):
        concat([first, disjoint], join="inner")


@pytest.mark.parametrize("join", ["exact", "inner"])
def test_a_unit_mismatch_always_raises(join: str) -> None:
    first, second = _first(), _second()
    first.mdata.mod["gene_expression"].uns["expression_unit"] = "log2_tpm_plus_1"
    second.mdata.mod["gene_expression"].uns["expression_unit"] = "tpm"

    with pytest.raises(ValueError, match="expression_unit.*FIRST='log2_tpm_plus_1'.*SECOND='tpm'"):
        concat([first, second], join=join)


def test_a_unit_recorded_by_only_one_input_raises_and_equal_units_are_kept() -> None:
    first, second = _first(), _second()
    first.mdata.mod["gene_expression"].uns["expression_unit"] = "tpm"

    with pytest.raises(ValueError, match="SECOND=not recorded"):
        concat([first, second])

    second.mdata.mod["gene_expression"].uns["expression_unit"] = "tpm"
    assert concat([first, second]).mdata.mod["gene_expression"].uns["expression_unit"] == "tpm"


def test_a_view_missing_in_one_input_raises_for_exact_and_is_dropped_with_a_warning_for_inner(
    caplog: pytest.LogCaptureFixture,
) -> None:
    second = drevalpy.synthetic(
        name="SECOND", n_samples=8, omics=("gene_expression", "methylation"), feature_names=MANY
    )

    with pytest.raises(ValueError, match=r"View 'methylation' is missing in \['FIRST'\]"):
        concat([_first(), second])
    with caplog.at_level(logging.WARNING):
        result = concat([_first(), second], join="inner")

    assert "methylation" not in result.mdata.mod
    assert "gene_expression" in result.mdata.mod
    assert "dropped view 'methylation'" in caplog.text


def test_layers_present_in_every_input_are_stacked_and_others_dropped(caplog: pytest.LogCaptureFixture) -> None:
    first, second = _first(), _second()
    for dataset in (first, second):
        view = dataset.mdata.mod["gene_expression"]
        view.layers["counts"] = np.asarray(view.X) * 2
    first.mdata.mod["gene_expression"].layers["only_first"] = first.mdata.mod["gene_expression"].X

    with caplog.at_level(logging.WARNING):
        view = concat([first, second]).mdata.mod["gene_expression"]

    assert view.layers is not None
    assert set(view.layers.keys()) - {None} == {"counts"}
    np.testing.assert_array_equal(
        np.asarray(view.layers["counts"])[10:], np.asarray(second.mdata.mod["gene_expression"].X) * 2
    )
    assert "only_first" in caplog.text


def test_a_sample_without_a_view_row_stays_a_row_of_the_result() -> None:
    first = drevalpy.synthetic(name="FIRST", n_samples=10, omics={"gene_expression": 6}, feature_names=MANY)

    result = concat([first, _second()])

    assert result.mdata.mod["gene_expression"].n_obs == 6 + 8
    assert result.response.n_obs == 18


def test_response_columns_are_the_union_with_nan_where_a_drug_is_absent() -> None:
    first, second = _first(), _second()

    result = concat([first, second])
    matrix = result.response_matrix

    assert list(result.drug_ids) == [str(100000 + i) for i in range(6)]
    np.testing.assert_array_equal(matrix[:10, :4], first.response_matrix)
    np.testing.assert_array_equal(matrix[10:], second.response_matrix)
    assert np.isnan(matrix[:10, 4:]).all()


def test_layers_are_unioned_and_a_layer_missing_in_one_input_is_nan_there() -> None:
    first, second = _first(), _second()
    del second.response.layers["R2"]

    result = concat([first, second])

    r2 = result.get_response_layer("R2")
    np.testing.assert_array_equal(r2[:10, :4], first.get_response_layer("R2"))
    assert np.isnan(r2[10:]).all()
    np.testing.assert_array_equal(result.get_response_layer("LN_IC50")[10:], second.get_response_layer("LN_IC50"))


def test_response_obs_and_var_merge() -> None:
    first, second = _first(), _second()
    first.response.obs["native_ids"] = "a"
    first.response.var["target"] = [np.nan, "EGFR", np.nan, np.nan]
    second.response.var["target"] = ["ABL", "OTHER", np.nan, "MEK", "RAF", np.nan]
    first.response.var["is_combination"] = False
    second.response.var["is_combination"] = False

    response = concat([first, second]).response

    assert response.obs.index[0] == "FIRST::SYNTH-000"
    assert response.obs.loc["FIRST::SYNTH-000", "native_ids"] == "a"
    assert response.obs.loc["SECOND::SYNTH-000", "tissue"] == second.sample_meta.loc["SYNTH-000", "tissue"]
    assert response.var["target"].iloc[:2].tolist() == ["ABL", "EGFR"]
    assert response.var.loc["100003", "target"] == "MEK"
    assert response.var["is_combination"].dtype == bool
    assert response.var.loc["100005", "drug_name"] == "synthdrug5"


def test_smiles_conflicts_raise_and_a_missing_smiles_is_filled_from_the_other_input() -> None:
    conflicting = _second()
    conflicting.response.var.loc["100001", "canonical_smiles"] = "CCO"
    conflicting.response.var.loc["100003", "canonical_smiles"] = "CCN"
    gap = _second()
    gap.response.var["canonical_smiles"] = gap.response.var["canonical_smiles"].astype(object)
    gap.response.var.loc["100001", "canonical_smiles"] = np.nan

    with pytest.raises(ValueError, match=r"canonical_smiles differs.*2 drug IDs: 100001, 100003"):
        concat([_first(), conflicting])

    filled = concat([_first(), gap]).response.var
    assert filled.loc["100001", "canonical_smiles"] == _first().response.var.loc["100001", "canonical_smiles"]


def test_response_uns_must_be_equal_to_be_kept() -> None:
    first, second = _first(), _second()
    first.response.uns["x_column"] = "pEC50"
    second.response.uns["x_column"] = "AUC"

    with pytest.raises(ValueError, match=r"response: uns\['x_column'\]"):
        concat([first, second])

    second.response.uns["x_column"] = "pEC50"
    assert concat([first, second]).response.uns["x_column"] == "pEC50"


def test_extra_response_modalities_are_stacked_like_the_response_or_dropped(caplog: pytest.LogCaptureFixture) -> None:
    first, second = _first(), _second()
    both_first = _rebuilt(first, response_rr1=_extra_response(first, 1))
    both_second = _rebuilt(second, response_rr1=_extra_response(second, 2))

    extra = concat([both_first, both_second]).mdata.mod["response_rr1"]
    with caplog.at_level(logging.WARNING):
        dropped = concat([both_first, _second()])

    assert extra.shape == (18, 6)
    assert extra.obs_names[10] == "SECOND::SYNTH-000"
    assert extra.uns["x_column"] == "pEC50"
    assert "rr_seed" not in extra.uns
    assert extra.layers is not None
    assert "LN_IC50" in extra.layers
    np.testing.assert_array_equal(np.asarray(extra.X)[:10, :4], np.asarray(both_first.mdata.mod["response_rr1"].X))
    assert "response_rr1" not in dropped.mdata.mod
    assert "dropped modality 'response_rr1'" in caplog.text


def test_replicate_fits_are_stacked_or_dropped_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    first, second = _first(), _second()
    for dataset in (first, second):
        dataset.response.uns[KEY] = fits_table(list(dataset.sample_ids), list(dataset.drug_ids))

    fits = concat([first, second]).response.uns[KEY]
    with caplog.at_level(logging.WARNING):
        dropped = concat([first, _second()])

    assert len(fits) == len(first.response.uns[KEY]) + len(second.response.uns[KEY])
    assert fits[SAMPLE_COLUMN].iloc[0] == "FIRST::SYNTH-000"
    assert fits[SAMPLE_COLUMN].iloc[-1] == "SECOND::SYNTH-007"
    assert first.response.uns[KEY][SAMPLE_COLUMN].iloc[0] == "SYNTH-000"
    assert KEY not in dropped.response.uns
    assert f"dropped response uns['{KEY}'], missing in ['SECOND']" in caplog.text


def test_uns_keys_are_kept_when_equal_and_dropped_with_a_warning_otherwise(caplog: pytest.LogCaptureFixture) -> None:
    first, second = _first(), _second()
    first.mdata.uns.update({"shared": "same", "differs": "a", "drug_graphs": {"1": [1, 2]}})
    second.mdata.uns.update({"shared": "same", "differs": "b", "drug_graphs": {"1": [1, 2]}})
    first.response.obsm["pca_v0"] = np.zeros((10, 2))
    first.mdata.uns["precomputed_views"] = "{}"

    with caplog.at_level(logging.WARNING):
        result = concat([first, second])

    assert result.mdata.uns["shared"] == "same"
    assert result.mdata.uns["drug_graphs"] == {"1": [1, 2]}
    assert "differs" not in result.mdata.uns
    assert "differs" in caplog.text
    assert "precomputed_views" not in result.mdata.uns
    assert len(result.response.obsm) == 0
    assert "pca_v0" in caplog.text


def test_rejected_inputs() -> None:
    randomized = _second().with_randomization(make_randomization())
    combined = concat([_first(), _second()])

    with pytest.raises(InvalidInputError, match="at least two"):
        concat([_first()])
    with pytest.raises(InvalidInputError, match="unique"):
        concat([_first(), drevalpy.synthetic(name="FIRST", n_samples=6)])
    with pytest.raises(InvalidInputError, match="must not contain"):
        concat([_first(), drevalpy.synthetic(name="A::B", n_samples=6)])
    with pytest.raises(InvalidInputError, match=r"Randomized datasets cannot be concatenated: \['SECOND'\]"):
        concat([_first(), randomized])
    with pytest.raises(InvalidInputError, match="already have a 'study'"):
        concat([combined, drevalpy.synthetic(name="THIRD", n_samples=6)])
    with pytest.raises(ValueError, match="'outer' is not a valid Join"):
        concat([_first(), _second()], join="outer")  # type: ignore[arg-type]


def test_inputs_are_unchanged_after_concat() -> None:
    first, second = _first(), _second()
    for dataset in (first, second):
        dataset.mdata.uns["shared"] = {"k": [1, 2]}
    before = [
        (
            dataset.name,
            dataset.response_matrix.copy(),
            dataset.mdata.obs.copy(),
            dataset.mdata.mod["gene_expression"].X.copy(),
            list(dataset.sample_ids),
            list(dataset.mdata.mod),
        )
        for dataset in (first, second)
    ]

    result = concat([first, second])
    result.response.X[:] = 0
    result.mdata.uns["shared"]["k"].append(3)

    for dataset, (name, matrix, obs, expression, ids, modalities) in zip((first, second), before, strict=True):
        assert dataset.name == name
        np.testing.assert_array_equal(dataset.response_matrix, matrix)
        pd.testing.assert_frame_equal(dataset.mdata.obs, obs)
        np.testing.assert_array_equal(dataset.mdata.mod["gene_expression"].X, expression)
        assert list(dataset.sample_ids) == ids
        assert list(dataset.mdata.mod) == modalities
        assert "study" not in dataset.mdata.obs.columns
        assert dataset.mdata.uns["shared"] == {"k": [1, 2]}


def test_save_load_round_trip_preserves_the_result_and_the_loaded_result_splits(tmp_path: UPath) -> None:
    result = concat([_first(), _second()])
    path = tmp_path / "both.h5mu"

    result.save(str(path))
    loaded = Dataset.load(path)
    folds = drevalpy.split(loaded, "LPO", n_splits=3)

    assert loaded.name == "FIRST+SECOND"
    assert list(loaded.sample_ids) == list(result.sample_ids)
    assert list(loaded.drug_ids) == list(result.drug_ids)
    np.testing.assert_array_equal(loaded.response_matrix, result.response_matrix)
    np.testing.assert_array_equal(loaded.get_response_layer("R2"), result.get_response_layer("R2"))
    assert list(loaded.mdata.obs["study"].astype(str)) == list(result.mdata.obs["study"].astype(str))
    assert list(loaded.mdata.obs["source_sample_id"].astype(str)) == list(result.mdata.obs["source_sample_id"])
    assert len(folds) == 3
    assert all(not (fold.train.mask & fold.test.mask).any() for fold in folds)
    assert sum(int(fold.test.mask.sum()) for fold in folds) == int(np.isfinite(loaded.response_matrix).sum())
    assert len(drevalpy.split(result, "LPO", n_splits=2)) == 2


@pytest.mark.parametrize("mode", ["LSO", "LPO", "LPOSeen"])
def test_a_sample_measured_in_two_studies_is_in_one_part_of_every_fold(mode: str) -> None:
    result = concat([drevalpy.synthetic(name="GDSC2"), drevalpy.synthetic(name="CTRPv2", seed=1)])
    source = result.mdata.obs["source_sample_id"].reindex(result.sample_ids).to_numpy()
    keys = np.array([[(sample, "" if mode == "LSO" else drug) for drug in result.drug_ids] for sample in source])
    keys = np.char.add(np.char.add(keys[..., 0], "|"), keys[..., 1])

    folds = drevalpy.split(result, mode, n_splits=5)

    assert len(set(source)) < len(source)
    for fold in folds:
        train, val, test = (set(keys[part.mask].tolist()) for part in (fold.train, fold.val, fold.test))
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)


@pytest.mark.network
def test_the_published_screens_concatenate_and_split() -> None:
    gdsc1, gdsc2 = drevalpy.load("GDSC1"), drevalpy.load("GDSC2")
    n_samples = gdsc1.response.n_obs + gdsc2.response.n_obs
    n_drugs = len(set(gdsc1.drug_ids) | set(gdsc2.drug_ids))

    result = concat([gdsc1, gdsc2])
    del gdsc1, gdsc2

    assert result.response.shape == (n_samples, n_drugs)
    assert result.response.n_obs == 1938
    assert np.isfinite(np.asarray(result.response.layers["AUC_shared"])).any()
    assert len(drevalpy.split(result, "LPO")) == 5


def _with_ranges(dataset: Dataset, low: list[float], high: list[float], *, as_ln_ic50: bool = False) -> Dataset:
    """Give every curve of each drug the same tested range; optionally hold LN_IC50 in X and pEC50 as a layer."""
    response = dataset.response
    shape = response.shape
    response.layers["min_concentration"] = np.tile(np.asarray(low, dtype=np.float32), (shape[0], 1))
    response.layers["max_concentration"] = np.tile(np.asarray(high, dtype=np.float32), (shape[0], 1))
    if as_ln_ic50:
        response.layers["pEC50"] = np.asarray(response.X).copy()
        response.X = np.asarray(response.layers["LN_IC50"]).copy()
        response.uns["x_column"] = "LN_IC50"
    return dataset


def _expected_auc(dataset: Dataset, low: float, high: float, column: int) -> np.ndarray:
    from drevalpy.data import _logistic

    response = dataset.response
    pec50 = np.asarray(dataset.get_response_layer("pEC50"))[:, column]
    params = _logistic.CurveParams(
        pec50.astype(float), *(np.asarray(response.layers[name])[:, column].astype(float) for name in _CURVE)
    )
    return _logistic.auc(params, np.full(len(pec50), low), np.full(len(pec50), high))


_CURVE = ("slope", "front", "back")


def test_shared_auc_integrates_every_curve_over_the_range_both_studies_tested() -> None:
    first = _with_ranges(_first(), [0.01, 0.1, 1.0, 0.5], [10.0, 20.0, 30.0, 40.0])
    second = _with_ranges(_second(), [0.1, 0.05, 1.0, 0.5, 2.0, 2.0], [100.0, 5.0, 300.0, 40.0, 9.0, 9.0])
    expected_low = [0.1, 0.1, 1.0, 0.5, 2.0, 2.0]
    expected_high = [10.0, 5.0, 30.0, 40.0, 9.0, 9.0]

    result = concat([first, second])
    var = result.response.var
    area = result.get_response_layer("AUC_shared")

    np.testing.assert_allclose(var["auc_shared_low"], expected_low)
    np.testing.assert_allclose(var["auc_shared_high"], expected_high)
    assert result.response.layers["AUC_shared"].dtype == np.float32
    for column in range(4):
        low, high = expected_low[column], expected_high[column]
        np.testing.assert_allclose(area[:10, column], _expected_auc(first, low, high, column), rtol=1e-5)
        np.testing.assert_allclose(area[10:, column], _expected_auc(second, low, high, column), rtol=1e-5)
    # Drugs only the second study has take its own medians; the first study's rows are NaN there.
    np.testing.assert_allclose(area[10:, 4], _expected_auc(second, 2.0, 9.0, 4), rtol=1e-5)
    assert np.isnan(area[:10, 4:]).all()


def test_shared_auc_uses_the_median_over_the_curves_of_a_drug() -> None:
    first = _with_ranges(_first(), [0.01] * 4, [10.0] * 4)
    second = _with_ranges(_second(), [0.01] * 6, [10.0] * 6)
    first.response.layers["min_concentration"][:, 0] = np.array([1, 1, 1, 1, 1, 1, 1, 100, 100, np.nan])
    first.response.layers["max_concentration"][:, 1] = np.array([10, 10, 10, 10, 10, 10, 10, 1000, 1000, np.nan])

    var = concat([first, second]).response.var

    assert var["auc_shared_low"].iloc[0] == pytest.approx(1.0)
    assert var["auc_shared_high"].iloc[1] == pytest.approx(10.0)


def test_shared_auc_is_nan_without_a_common_range_but_the_bounds_are_recorded() -> None:
    first = _with_ranges(_first(), [0.01, 0.01, 1.0, 1.0], [1.0, 1.0, 10.0, 10.0])
    second = _with_ranges(_second(), [10.0, 0.5, 1.0, 1.0, 1.0, 1.0], [100.0, 5.0, 10.0, 10.0, 10.0, 10.0])

    result = concat([first, second])
    area = result.get_response_layer("AUC_shared")

    assert result.response.var["auc_shared_low"].iloc[0] == pytest.approx(10.0)
    assert result.response.var["auc_shared_high"].iloc[0] == pytest.approx(1.0)
    assert np.isnan(area[:, 0]).all()
    assert np.isfinite(area[~np.isnan(result.response_matrix[:, 2]), 2]).all()


def test_shared_auc_is_nan_where_a_curve_parameter_is_nan() -> None:
    first = _with_ranges(_first(), [0.01] * 4, [10.0] * 4)
    second = _with_ranges(_second(), [0.01] * 6, [10.0] * 6)
    first.response.layers["slope"][3, 2] = np.nan

    area = concat([first, second]).get_response_layer("AUC_shared")

    assert np.isnan(area[3, 2])
    assert np.isfinite(area[2, 2])


def test_shared_auc_reads_pec50_from_a_layer_when_x_holds_ln_ic50() -> None:
    plain_first, plain_second = _first(), _second()
    first = _with_ranges(_first(), [0.01] * 4, [10.0] * 4, as_ln_ic50=True)
    second = _with_ranges(_second(), [0.01] * 6, [10.0] * 6, as_ln_ic50=True)
    for _dataset, plain in ((first, plain_first), (second, plain_second)):
        _with_ranges(plain, [0.01] * len(plain.drug_ids), [10.0] * len(plain.drug_ids))

    result = concat([first, second])
    reference = concat([plain_first, plain_second])

    assert result.response.uns["x_column"] == "LN_IC50"
    np.testing.assert_allclose(
        result.get_response_layer("AUC_shared"), reference.get_response_layer("AUC_shared"), rtol=1e-5, equal_nan=True
    )


def test_an_input_without_the_curve_layers_skips_shared_auc_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    first = _with_ranges(_first(), [0.01] * 4, [10.0] * 4)
    second = _second()
    del second.response.layers["slope"]
    del second.response.layers["min_concentration"]

    with caplog.at_level(logging.WARNING):
        result = concat([first, second])

    messages = [record.getMessage() for record in caplog.records if "AUC_shared" in record.getMessage()]
    assert len(messages) == 1
    assert "SECOND: slope, min_concentration" in messages[0]
    assert "FIRST" not in messages[0]
    assert "AUC_shared" not in result.response.layers
    assert not {"auc_shared_low", "auc_shared_high"} & set(result.response.var.columns)


def test_shared_auc_error_is_the_delta_method_error_over_the_shared_range() -> None:
    from drevalpy.data import _logistic
    from drevalpy.data._range_auc import COVARIANCES, ERRORS

    first = _with_ranges(_first(), [0.01, 0.1, 1.0, 0.5], [10.0, 20.0, 30.0, 40.0])
    second = _with_ranges(_second(), [0.1, 0.05, 1.0, 0.5, 2.0, 2.0], [100.0, 5.0, 300.0, 40.0, 9.0, 9.0])

    result = concat([first, second])
    response = result.response
    error = np.asarray(response.layers["AUC_shared_error"])

    assert error.dtype == np.float32
    column = 1
    values = {name: np.asarray(response.layers[name])[:, column].astype(float) for name in (*ERRORS, "slope")}
    values.update({name: np.asarray(response.layers[name])[:, column].astype(float) for name in COVARIANCES.values()})
    pec50 = np.asarray(result.get_response_layer("pEC50"))[:, column].astype(float)
    params = _logistic.CurveParams(
        pec50,
        values["slope"],
        *(np.asarray(response.layers[name])[:, column].astype(float) for name in ("front", "back")),
    )
    cov = _logistic.covariance(
        _logistic.CurveParams(*(values[name] for name in ERRORS)),
        {pair: values[name] for pair, name in COVARIANCES.items()},
    )
    n = len(pec50)
    expected = _logistic.auc_error(params, cov, np.full(n, 0.1), np.full(n, 5.0))
    np.testing.assert_allclose(error[:, column], expected, rtol=1e-5, equal_nan=True)
    assert np.isfinite(error[~np.isnan(pec50), column]).all()


def test_an_input_without_covariances_gets_shared_auc_but_no_error(caplog: pytest.LogCaptureFixture) -> None:
    first = _with_ranges(_first(), [0.01] * 4, [10.0] * 4)
    second = _with_ranges(_second(), [0.01] * 6, [10.0] * 6)
    del second.response.layers["cov_pec50_slope"]

    with caplog.at_level(logging.WARNING):
        result = concat([first, second])

    assert "AUC_shared" in result.response.layers
    assert "AUC_shared_error" not in result.response.layers
    messages = [record.getMessage() for record in caplog.records if "AUC_shared_error" in record.getMessage()]
    assert messages == ["concat did not compute AUC_shared_error, parameter errors missing in SECOND: cov_pec50_slope"]


def test_the_inputs_harmonized_auc_is_not_carried_over(caplog: pytest.LogCaptureFixture) -> None:
    first, second = _first(), _second()
    for dataset in (first, second):
        response = dataset.response
        response.uns[KEY] = fits_table(list(response.obs_names), list(response.var_names))
        drevalpy.data.add_harmonized_auc(response)
    assert "AUC_harmonized" in first.response.uns[KEY].columns

    with caplog.at_level(logging.INFO, logger="drevalpy.data._range_auc"):
        result = concat([first, second])

    response = result.response
    assert not {"AUC_harmonized", "AUC_harmonized_error"} & set(response.layers)
    assert not {"auc_harmonized_low", "auc_harmonized_high"} & set(response.var.columns)
    assert not {"AUC_harmonized", "AUC_harmonized_error"} & set(response.uns[KEY].columns)
    messages = [record.getMessage() for record in caplog.records if "AUC_harmonized" in record.getMessage()]
    assert len(messages) == 1
    assert "AUC_shared" in messages[0]
