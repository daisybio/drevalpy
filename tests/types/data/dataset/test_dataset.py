"""Tests for ``Dataset`` against a synthetic dataset written to and read from disk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from upath import UPath

from drevalpy.data import split, synthetic
from drevalpy.data._replicate_fits import KEY
from drevalpy.models import DRPModel, ModelSpec
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.randomization import Randomization
from tests._round_trip import pickle_round_trip
from tests.data._replicate_fits_table import fits_table
from tests.synthetic import (
    BUILTIN_MEASURE,
    CNV_MODALITY,
    N_DRUGS,
    N_SAMPLES,
    OMICS_MODALITIES,
    make_randomization,
)


@pytest.fixture(scope="module")
def dataset(h5mu_path: UPath) -> Dataset:
    """The synthetic dataset read back from disk, shared by the tests that only read it."""
    return Dataset.load(h5mu_path)


@pytest.fixture()
def mutable_dataset(h5mu_path: UPath) -> Dataset:
    """A fresh read-back copy for a test that writes to its dataset."""
    return Dataset.load(h5mu_path)


class TestRoundTrip:
    def test_identity_and_structure_survive(self, dataset: Dataset, synthetic_dataset: Dataset):
        assert dataset.name == synthetic_dataset.name
        assert set(dataset.mdata.mod) == {"response", *OMICS_MODALITIES}
        assert CNV_MODALITY == "copy_number_variation"
        assert "Samples:" in repr(dataset)

    @pytest.mark.parametrize(("attr", "n"), [("sample_ids", N_SAMPLES), ("drug_ids", N_DRUGS)])
    def test_ids(self, dataset: Dataset, attr: str, n: int):
        ids = getattr(dataset, attr)
        assert ids.ndim == 1
        assert len(ids) == n
        assert ids.dtype.kind in ("U", "O")

    def test_an_unrandomized_dataset_reads_back_without_a_label(self, dataset: Dataset):
        assert dataset.randomization is None


class TestWithRandomization:
    def test_the_data_are_shared_and_left_alone(self, synthetic_dataset: Dataset):
        before = np.array(synthetic_dataset.mdata.mod["gene_expression"].X)

        randomized = synthetic_dataset.with_randomization(make_randomization())

        assert randomized.mdata.mod["gene_expression"] is synthetic_dataset.mdata.mod["gene_expression"]
        np.testing.assert_array_equal(randomized.mdata.mod["gene_expression"].X, before)
        assert randomized.mdata.uns["drug_graphs"] is synthetic_dataset.mdata.uns["drug_graphs"]

    def test_the_test_name_and_measure_are_kept_in_the_copy_and_the_original_is_unrandomized(
        self, synthetic_dataset: Dataset
    ):
        test = make_randomization()
        randomized = synthetic_dataset.with_randomization(test)

        assert randomized.name == synthetic_dataset.name
        assert randomized.measure == synthetic_dataset.measure
        assert randomized.randomization == test
        assert synthetic_dataset.randomization is None


class TestPickle:
    def test_a_dataset_survives_pickling_as_a_worker_process_receives_it(self, synthetic_dataset: Dataset):
        test = make_randomization()
        dataset = synthetic_dataset.with_measure("AUC").with_randomization(test)

        copy = pickle_round_trip(dataset)

        assert (copy.name, copy.measure, copy.randomization) == (dataset.name, "AUC", test)
        assert set(copy.mdata.mod) == set(dataset.mdata.mod)
        np.testing.assert_array_equal(copy.response_matrix, dataset.response_matrix)
        np.testing.assert_array_equal(copy.sample_meta.index, dataset.sample_meta.index)


class TestRandomizationRoundTrip:
    pytestmark = pytest.mark.slow

    def test_the_randomization_survives(self, synthetic_dataset: Dataset, tmp_path):
        test = make_randomization()
        randomized = synthetic_dataset.with_randomization(test)
        randomized.save(UPath(tmp_path) / "randomized.h5mu")

        reloaded = Dataset.load(UPath(tmp_path) / "randomized.h5mu")

        assert reloaded.randomization == test


class TestIdentity:
    pytestmark = pytest.mark.slow

    def test_name_and_randomization_are_read_from_uns(self, dataset: Dataset):
        randomized = dataset.with_randomization(make_randomization())

        assert randomized.name == randomized.mdata.uns["dataset_name"]
        assert Randomization.from_json(randomized.mdata.uns["randomization"]) == make_randomization()
        assert "SVRC (gene_expression)" in repr(randomized)
        assert "randomization" not in dataset.mdata.uns

    def test_save_creates_the_parent_directory_and_leaves_the_dataset_untouched(self, dataset: Dataset, tmp_path):
        keys_before = set(dataset.mdata.uns)

        dataset.save(UPath(tmp_path) / "nested" / "dir" / "copy.h5mu")

        assert (UPath(tmp_path) / "nested" / "dir" / "copy.h5mu").exists()
        assert set(dataset.mdata.uns) == keys_before


class TestResponse:
    def test_response_matrix(self, dataset: Dataset):
        mat = dataset.response_matrix
        assert mat.shape == (N_SAMPLES, N_DRUGS)
        assert mat.dtype == np.float32
        assert np.isnan(mat).any()
        assert not np.isnan(mat).all()

    def test_response_layers(self, dataset: Dataset):
        auc = dataset.get_response_layer("AUC")
        assert auc.shape == (N_SAMPLES, N_DRUGS)
        layer = dataset.get_response_layer(BUILTIN_MEASURE)
        np.testing.assert_array_equal(np.isnan(layer), np.isnan(dataset.response_matrix))
        with pytest.raises(KeyError, match="nonexistent"):
            dataset.get_response_layer("nonexistent")


class TestMetadata:
    def test_sample_meta_and_tissue(self, dataset: Dataset):
        meta = dataset.sample_meta
        assert "tissue" in meta.columns
        assert "cell_line_name" not in meta.columns  # a dataset without the optional cell-line columns
        assert len(dataset.sample_column("tissue", dataset.sample_ids[:5])) == 5
        assert len(dataset.sample_column("tissue", np.array(["FAKE_ID"]))) == 1
        assert len(np.unique(dataset.sample_column("tissue", dataset.sample_ids))) >= 3


class TestReplicateFitsRoundTrip:
    pytestmark = pytest.mark.slow

    def test_the_table_and_its_dtypes_survive_save_and_load(self, mutable_dataset: Dataset, tmp_path: UPath):
        table = fits_table(list(mutable_dataset.sample_ids), list(mutable_dataset.drug_ids), extra="cell_batch")
        mutable_dataset.response.uns[KEY] = table
        path = UPath(tmp_path) / "with_fits.h5mu"

        mutable_dataset.save(path)
        loaded = Dataset.load(path).response.uns[KEY]

        pd.testing.assert_frame_equal(loaded, table, check_index_type=False)
        assert loaded["replicate"].dtype == np.int32
        assert loaded["AUC"].dtype == np.float32
        assert isinstance(loaded["cell_batch"].dtype, pd.CategoricalDtype)


class TestTissueOnlyObs:
    def test_obs_has_only_tissue_and_an_unnamed_index(self, dataset: Dataset):
        assert list(dataset.sample_meta.columns) == ["tissue"]
        assert dataset.sample_meta.index.name is None

    @pytest.mark.parametrize("mode", ["LSO", "LTO"])
    def test_sample_and_tissue_out_splits_run(self, dataset: Dataset, mode: str):
        folds = split(dataset, mode=mode, n_splits=3)

        assert len(folds) == 3
        assert all(fold.train.mask.any() and fold.test.mask.any() for fold in folds)

    def test_a_naive_baseline_trains_and_predicts(self, dataset: Dataset):
        fold = split(dataset, mode="LTO", n_splits=3)[0]
        model = DRPModel(ModelSpec.from_name("NaiveMeanEffectsPredictor"))

        model.train(dataset, fold.train)
        predictions = model.predict(dataset, fold.test)

        assert predictions.shape == (int(fold.test.mask.sum()),)
        assert np.isfinite(predictions).any()


@pytest.fixture(scope="module")
def annotated() -> Dataset:
    ds = synthetic(n_samples=2, n_drugs=2)
    ds.mdata.obs["study"] = ["A", "B"]
    ds.mdata.obs["score"] = [0.5, 1.5]
    return ds


class TestSampleColumn:
    def test_returns_values_in_the_order_of_the_requested_ids(self, annotated: Dataset) -> None:
        ids = annotated.sample_ids[::-1]

        assert annotated.sample_column("study", ids).tolist() == ["B", "A"]

    def test_unknown_ids_give_nan(self, annotated: Dataset) -> None:
        values = annotated.sample_column("study", np.array([annotated.sample_ids[0], "NOPE"]))

        assert values[0] == "A"
        assert np.isnan(values[1])

    def test_a_numeric_column_stays_numeric_with_unknown_ids(self, annotated: Dataset) -> None:
        values = annotated.sample_column("score", np.array([annotated.sample_ids[1], "NOPE"]))

        assert values.dtype == np.float64
        assert values[0] == 1.5
        assert np.isnan(values[1])

    def test_missing_column_names_the_available_ones(self, annotated: Dataset) -> None:
        with pytest.raises(KeyError, match=r"'nope'.*Available:.*tissue.*study"):
            annotated.sample_column("nope", annotated.sample_ids)
