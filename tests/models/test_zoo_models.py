"""Train/predict/round-trip gate for the zoo models, global and single-drug, on a Leave-Tissue-Out fold."""

from __future__ import annotations

import tempfile
from typing import Any

import numpy as np
import pytest
import torch

from drevalpy._utils.seed import seed_everything
from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.models import DRPModel, ModelSpec, zoo
from drevalpy.models.config import FeaturizerConfig, ModelConfig, from_recipe
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import FeatureSource
from drevalpy.types.enums import EarlyStopping
from tests.synthetic.variants import (
    SUPPORTED_GLOBAL_MODELS,
    SUPPORTED_SINGLE_DRUG_MODELS,
    build_partial_coverage_dataset,
    model_param,
    small_hyperparameters,
)

pytestmark = pytest.mark.slow


def _zoo_config_variant(name: str, **updates: Any) -> ModelConfig:
    """Build a variant of a zoo preset by re-validating an updated dump."""
    payload = zoo.get(name).model_dump(mode="python")
    payload.update(updates)
    return ModelConfig.model_validate(payload)


def _resolve_global_model_name(model_name: str) -> tuple[str, str]:
    whole_name = model_name
    if model_name.startswith("SimpleNeuralNetwork"):
        model_name = "SimpleNeuralNetwork"
    return whole_name, model_name


def _construct_global_model_spec(whole_name: str, model_name: str) -> ModelSpec:
    if whole_name == "SimpleNeuralNetwork[chemberta]":
        config = _zoo_config_variant(
            "SimpleNeuralNetwork",
            drug_featurizer=FeaturizerConfig(
                name="view",
                side="drug",
                view="chemberta",
            ),
        )
        return ModelSpec(model_name, config)
    if whole_name == "PaccMann":
        config = _zoo_config_variant(
            "PaccMann",
            sample_featurizer=FeaturizerConfig(
                name="paccmannNetworkPropGenesReduced",
                side="sample",
                options={"arcsinh": False, "fit_on_pairs": True},
            ),
            drug_featurizer=FeaturizerConfig(
                name="smilesTokens", side="drug", options={"padding_length": 64, "n_variants": 4}
            ),
        )
        return ModelSpec(model_name, config)
    return ModelSpec.from_name(model_name)


def _stub_molgnet_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve seeded node embeddings in place of the MolGNet checkpoint, which needs a download."""

    def embed(smiles: str) -> np.ndarray:
        return np.random.default_rng(len(smiles)).normal(size=(5 + len(smiles) % 7, 768)).astype(np.float32)

    monkeypatch.setattr("drevalpy.components.featurizers.drug.molgnet._compute_molgnet_embedding", embed)


def _first_lto_fold(dataset: Dataset) -> Fold:
    """Return the first Leave-Tissue-Out fold of *dataset*."""
    from drevalpy.data import CurveQuality
    from drevalpy.registry.splitter import splitter_registry

    return splitter_registry.get("LTO")(dataset, n_splits=2, validation_ratio=0.7, quality=CurveQuality.off())[0]


def _train(model: DRPModel, dataset: Dataset, fold: Fold) -> None:
    """Train *model* on the fold's training scope, early-stopping on whole validation tissues when supported.

    The test scope is the unlabelled scope, which a transductive model sees and an inductive one ignores.
    """
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        model.train(
            dataset,
            fold.train,
            early_stopping_scope=early_stopping_split(dataset, fold, "LTO")[0]
            if model.spec.early_stopping is not EarlyStopping.NONE
            else None,
            unlabelled_scope=fold.test,
            model_checkpoint_dir=checkpoint_dir,
        )


def _assert_round_trips(
    model: DRPModel,
    dataset: Dataset,
    scope: SelectionMask,
    preds: np.ndarray,
) -> None:
    """Assert a save/load cycle reproduces the prediction shape."""
    with tempfile.TemporaryDirectory() as model_dir:
        saved_model = f"{model_dir}/model"
        model.save(saved_model)
        loaded_model = DRPModel.load(saved_model)
        assert isinstance(loaded_model, DRPModel)
        np.testing.assert_allclose(preds, loaded_model.predict(dataset, scope), rtol=1e-5, atol=1e-6)


def _resolve_single_drug_model_name(whole_name: str) -> str:
    if whole_name.startswith("SingleDrugRandomForest"):
        return "SingleDrugRandomForest"
    if whole_name.startswith("SingleDrugElasticNet"):
        return "SingleDrugElasticNet"
    return whole_name


def _construct_single_drug_spec(whole_name: str, model_name: str) -> ModelSpec:
    if whole_name.endswith("[proteomics]"):
        predictor_token = model_name.replace("SingleDrug", "singleDrug")
        return ModelSpec(model_name, from_recipe(f"normalizedProteomics:{predictor_token}"))
    return ModelSpec.from_name(model_name)


@pytest.mark.parametrize("model_name", [model_param(name) for name in SUPPORTED_GLOBAL_MODELS])
def test_global_models(synthetic_dataset: Dataset, model_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each global model trains, predicts and reloads on a Leave-Tissue-Out fold."""
    if model_name == "RandomForestAEMolGNet":
        _stub_molgnet_embeddings(monkeypatch)
    fold = _first_lto_fold(synthetic_dataset)

    whole_name, model_name = _resolve_global_model_name(model_name)
    spec = _construct_global_model_spec(whole_name, model_name)
    model = DRPModel(spec, small_hyperparameters(model_name), check_values=False)

    _train(model, synthetic_dataset, fold)

    preds = model.predict(synthetic_dataset, fold.test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] > 0

    _assert_round_trips(model, synthetic_dataset, fold.test, preds)


def test_multi_view_neural_network_custom_views(synthetic_dataset: Dataset) -> None:
    fold = _first_lto_fold(synthetic_dataset)
    spec = ModelSpec(
        "MultiViewNeuralNetwork",
        _zoo_config_variant(
            "MultiViewNeuralNetwork", sample_featurizer=FeaturizerConfig(name="view", side="sample", view="methylation")
        ),
    )
    model = DRPModel(spec, {"units_per_layer": [2, 2], "dropout_prob": 0.3, "max_epochs": 1}, check_values=False)

    _train(model, synthetic_dataset, fold)

    preds = model.predict(synthetic_dataset, fold.test)
    assert preds.shape[0] > 0
    _assert_round_trips(model, synthetic_dataset, fold.test, preds)


def test_partial_omics_coverage_trains() -> None:
    dataset = build_partial_coverage_dataset()
    assert np.isnan(FeatureSource(dataset, "sample").view("gene_expression", dataset.sample_ids)).all(axis=1).any()
    fold = _first_lto_fold(dataset)
    model = DRPModel(
        ModelSpec.from_name("SimpleNeuralNetwork"), {"units_per_layer": [2, 2], "max_epochs": 1}, check_values=False
    )

    with tempfile.TemporaryDirectory() as tmpdirname:
        model.train(dataset, fold.train, model_checkpoint_dir=tmpdirname)


@pytest.mark.parametrize("model_name", [model_param(name) for name in SUPPORTED_SINGLE_DRUG_MODELS])
def test_single_drug_models(synthetic_dataset: Dataset, model_name: str) -> None:
    """Each single-drug model trains, predicts and reloads on a Leave-Tissue-Out fold."""
    seed_everything(42)

    whole_name = model_name
    model_name = _resolve_single_drug_model_name(whole_name)

    fold = _first_lto_fold(synthetic_dataset)

    spec = _construct_single_drug_spec(whole_name, model_name)
    model = DRPModel(spec, small_hyperparameters(model_name), check_values=False)

    _train(model, synthetic_dataset, fold)

    preds = model.predict(synthetic_dataset, fold.test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] > 0

    with tempfile.TemporaryDirectory() as model_dir:
        saved_model = f"{model_dir}/model"
        model.save(saved_model)
        loaded_model = DRPModel.load(saved_model)
        assert isinstance(loaded_model, DRPModel)
        np.testing.assert_allclose(preds, loaded_model.predict(synthetic_dataset, fold.test), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "model_name",
    [model_param(name) for name in SUPPORTED_SINGLE_DRUG_MODELS if not name.endswith("[proteomics]")],
)
def test_n_jobs_changes_the_speed_not_the_model(synthetic_dataset: Dataset, model_name: str, tmp_path) -> None:
    """Fitting the drugs in two worker processes gives the model of fitting them one after the other."""
    name = _resolve_single_drug_model_name(model_name)
    fold = _first_lto_fold(synthetic_dataset)
    spec = _construct_single_drug_spec(model_name, name)
    hpam_combi = small_hyperparameters(name)
    if name in ("MOLIR", "SuperFELTR"):
        hpam_combi["mini_batch"] = 3  # at most the 3 or 4 training pairs of a drug, so every drug really trains

    predictions, restored = {}, {}
    # Workers run torch single-threaded; so does the calling process here, or the float sums differ.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for n_jobs in (1, 2):
            seed_everything(42)
            model = DRPModel(spec, hpam_combi, check_values=False)
            model.train(
                synthetic_dataset,
                fold.train,
                early_stopping_scope=early_stopping_split(synthetic_dataset, fold, "LTO")[0]
                if spec.early_stopping is not EarlyStopping.NONE
                else None,
                unlabelled_scope=fold.test,
                model_checkpoint_dir=tmp_path / f"checkpoints_{n_jobs}",
                n_jobs=n_jobs,
            )
            predictions[n_jobs] = model.predict(synthetic_dataset, fold.test)
            model.save(tmp_path / f"model_{n_jobs}")
            restored[n_jobs] = DRPModel.load(tmp_path / f"model_{n_jobs}").predict(synthetic_dataset, fold.test)
    finally:
        torch.set_num_threads(threads)

    assert np.isfinite(predictions[1]).all()
    np.testing.assert_array_equal(predictions[1], predictions[2])
    np.testing.assert_array_equal(restored[1], restored[2])
    np.testing.assert_allclose(predictions[2], restored[2], rtol=1e-5, atol=1e-5)


DIPK_ARTIFACT_SHA256 = {
    "MolGNet.pt": "0e644baeddb1649dee2d48154b5122cca4e7f3e0bbc326bb0c513fcee3eba2be",
    "human_ppi_features.tsv": "0ce65e25a400a1f4196b5a6478e285bd5ff149293d058f1bb0960f6e645091b2",
    "gene_list_sel.txt": "f1152ffe156bab2e8db1c5ffd5b6ce2e74d167fe220cfc14abc653e13a9b8720",
}


@pytest.mark.network
class TestDIPKArtifactIntegration:
    """Train the full facade with actual pretrained PPI and MolGNet artifacts."""

    def test_raw_features_train_and_restore(self, tmp_path) -> None:
        import hashlib

        from drevalpy.data.artifacts import get_artifact
        from tests.components.predictors.literature._helpers import _isolated_reference_rng
        from tests.synthetic.builders import build_synthetic_dataset

        for name, sha256 in DIPK_ARTIFACT_SHA256.items():
            # Actual cached/downloaded bytes, with no artifact or backend mocking.
            assert hashlib.sha256(get_artifact(name).read_bytes()).hexdigest() == sha256

        with _isolated_reference_rng():
            dataset = build_synthetic_dataset(seed=0)
            fold = _first_lto_fold(dataset)
            model = DRPModel(
                ModelSpec.from_name("DIPK"), {"epochs": 2, "epochs_autoencoder": 2, "batch_size": 8, "heads": 1}
            )
            model.train(
                dataset,
                fold.train,
                early_stopping_scope=early_stopping_split(dataset, fold, "LTO")[0],
                model_checkpoint_dir=str(tmp_path),
            )
            predictions = model.predict(dataset, fold.test)
            assert np.isfinite(predictions).all()
            saved_model = str(tmp_path / "model")
            model.save(saved_model)
            restored = DRPModel.load(saved_model)
            np.testing.assert_allclose(predictions, restored.predict(dataset, fold.test), rtol=1e-5, atol=1e-6)
