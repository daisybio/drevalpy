"""Tests for the autoencoder featurizers (AE and DIPK gene expression)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.components.featurizers.sample._gene_expression_encoder import (
    GeneExpressionEncoder,
    encode_gene_expression,
)
from drevalpy.components.featurizers.sample.ae_gene_expression import AEGeneExpressionFeaturizer
from drevalpy.components.featurizers.sample.dipk_gene_expression import DIPKGeneExpressionFeaturizer
from drevalpy.errors import InvalidInputError, NotFittedError
from drevalpy.types.data.feature_source import FeatureSource
from tests._feature_source import MockFeatureSource
from tests._round_trip import pickle_round_trip
from tests.components.featurizers.sample._helpers import use_gene_lists
from tests.models.synthetic_fixtures import synthetic_model_dataset

_ENCODER_MODULE = "drevalpy.components.featurizers.sample._gene_expression_encoder"
_GENES = ["a", "b", "c", "d"]


class _UnitSource(MockFeatureSource):
    def __init__(self, unit: str | None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._unit = unit

    def expression_unit(self, name: str) -> str | None:
        return self._unit if name == "gene_expression" else None


def _source(n: int = 6, unit: str | None = None) -> MockFeatureSource:
    rng = np.random.default_rng(0)
    return _UnitSource(
        unit,
        features={f"cl{i}": {"gene_expression": rng.uniform(1.0, 9.0, size=len(_GENES))} for i in range(n)},
        meta_info={"gene_expression": _GENES},
    )


def _ae(**kwargs) -> AEGeneExpressionFeaturizer:
    return AEGeneExpressionFeaturizer(gene_list=None, **kwargs)


def _zscore(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([(row - np.mean(row)) / np.std(row, ddof=1) for row in matrix])


def _fit(featurizer, source: MockFeatureSource, train=("cl0", "cl1"), es=("cl2",)):
    return featurizer.fit(source, FitEntities(np.array(train), es_pairs=np.array(es)))


@pytest.fixture
def recording_trainer(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace the autoencoder trainer, which both featurizers import inside their methods, by a recorder."""
    seen: dict = {"calls": 0}

    def _train(train, validation, epochs, **kwargs):
        seen.update(train=train, validation=validation, epochs=epochs, **kwargs)
        seen["calls"] += 1
        return GeneExpressionEncoder(train.shape[1], 512, [16])

    monkeypatch.setattr(f"{_ENCODER_MODULE}.train_gene_expression_autoencoder", _train)
    return seen


_VARIANTS = [
    pytest.param(lambda **kwargs: _ae(**kwargs), lambda matrix: matrix, id="ae"),
    pytest.param(lambda **kwargs: DIPKGeneExpressionFeaturizer(**kwargs), _zscore, id="dipk"),
]


def test_defaults_and_hyperparameter_space() -> None:
    assert AEGeneExpressionFeaturizer.default_hyperparameters() == {
        "epochs_autoencoder": 2000,
        "lr_autoencoder": 1e-4,
        "patience_autoencoder": 50,
        "batch_size_autoencoder": 32,
        "latent_dim_autoencoder": 512,
        "hidden_dims_autoencoder": [2048, 1024],
    }
    assert AEGeneExpressionFeaturizer()._gene_list == "tcga_autoencoder_genes_available"
    assert DIPKGeneExpressionFeaturizer.default_hyperparameters() == {
        "epochs_autoencoder": 1000,
        "lr_autoencoder": 1e-4,
        "patience_autoencoder": 3,
        "batch_size_autoencoder": 1024,
    }
    assert DIPKGeneExpressionFeaturizer.get_hyperparameter_space()["epochs_autoencoder"]["high"] >= 2000
    assert AEGeneExpressionFeaturizer.requires_early_stopping
    assert DIPKGeneExpressionFeaturizer.requires_early_stopping


def test_ae_tunes_only_the_learning_rate_and_the_size_and_architecture_of_the_autoencoder() -> None:
    space = AEGeneExpressionFeaturizer.get_hyperparameter_space()

    tuned = {name for name, entry in space.items() if entry["type"] != "fixed"}
    assert tuned == {"lr_autoencoder", "latent_dim_autoencoder", "hidden_dims_autoencoder"}
    # Early stopping decides the epoch count, and a batch size of 32 suits the few hundred unique samples.
    assert set(space) - tuned == {"epochs_autoencoder", "patience_autoencoder", "batch_size_autoencoder"}
    for name in ("latent_dim_autoencoder", "hidden_dims_autoencoder"):
        assert space[name]["default"] in space[name]["choices"]


def test_ae_forwards_the_size_and_architecture_of_the_autoencoder(recording_trainer) -> None:
    _fit(_ae(latent_dim_autoencoder=64, hidden_dims_autoencoder=[16, 8]), _source(n=4))

    assert recording_trainer["latent_dim"] == 64
    assert recording_trainer["h_dims"] == [16, 8]
    assert recording_trainer["batch_size"] == 32


@pytest.mark.parametrize(("make", "preprocess"), _VARIANTS)
def test_fits_on_unique_training_samples_and_forwards_the_settings(recording_trainer, make, preprocess) -> None:
    source = _source(n=4)

    make(epochs_autoencoder=7, lr_autoencoder=5e-3, patience_autoencoder=11, batch_size_autoencoder=2).fit(
        source,
        FitEntities(
            np.array(["cl1", "cl0"]),
            train_pairs=np.array(["cl1", "cl0", "cl1", "cl1", "cl0"]),
            es_pairs=np.array(["cl3", "cl3", "cl2"]),
        ),
    )

    seen = recording_trainer
    assert (seen["epochs"], seen["lr"], seen["patience"], seen["batch_size"]) == (7, 5e-3, 11, 2)
    np.testing.assert_allclose(seen["train"], preprocess(source.view("gene_expression", np.array(["cl0", "cl1"]))))
    np.testing.assert_allclose(seen["validation"], preprocess(source.view("gene_expression", np.array(["cl2", "cl3"]))))


def test_dipk_zscores_every_sample_row_and_ae_leaves_the_rows_raw(recording_trainer) -> None:
    source = _source(n=4)

    _fit(DIPKGeneExpressionFeaturizer(), source)
    np.testing.assert_allclose(recording_trainer["train"].mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(recording_trainer["train"].std(axis=1, ddof=1), 1.0)

    _fit(_ae(), source)
    assert not np.allclose(recording_trainer["train"].mean(axis=1), 0.0)


@pytest.mark.parametrize(("unit", "log_applied"), [("log2_tpm_plus_1", False), (None, False), ("TPM", True)])
@pytest.mark.parametrize(("make", "preprocess"), _VARIANTS)
def test_log2_applies_only_to_linear_units(recording_trainer, make, preprocess, unit, log_applied) -> None:
    source = _source(unit=unit)

    _fit(make(), source)

    raw = source.view("gene_expression", np.array(["cl0", "cl1"]))
    np.testing.assert_allclose(recording_trainer["train"], preprocess(np.log2(raw + 1) if log_applied else raw))


def test_dipk_reads_the_expression_unit_from_a_real_dataset(recording_trainer) -> None:
    dataset = synthetic_model_dataset(n_features_per_view=4)
    dataset.mdata.mod["gene_expression"].uns["expression_unit"] = "tpm"
    ids = np.array(["cl1", "cl2"])
    source = FeatureSource(dataset, "sample")

    DIPKGeneExpressionFeaturizer().fit(source, FitEntities(ids, es_pairs=ids))

    raw = source.view("gene_expression", ids)
    np.testing.assert_allclose(recording_trainer["train"], _zscore(np.log2(raw + 1)), rtol=1e-5)


@pytest.mark.parametrize(("unit", "log_applied"), [("tpm", True), (None, False)])
def test_dipk_preprocessing_logs_linear_units_and_zscores_each_row(unit, log_applied) -> None:
    source = _source(unit=unit)
    raw = source.view("gene_expression", np.array(["cl0", "cl1", "cl2"]))

    actual = DIPKGeneExpressionFeaturizer()._preprocess(source, raw)

    np.testing.assert_allclose(actual, _zscore(np.log2(raw + 1) if log_applied else raw))


def test_dipk_preprocess_promotes_integer_counts_to_float() -> None:
    source = _source(unit=None)
    counts = np.array([[1, 2, 4, 8], [3, 3, 5, 9]])

    actual = DIPKGeneExpressionFeaturizer()._preprocess(source, counts)

    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, _zscore(counts.astype(np.float64)))


def test_ae_transform_encodes_with_the_fitted_encoder_and_survives_pickling(recording_trainer) -> None:
    source = _source(unit="tpm")
    featurizer = _fit(_ae(epochs_autoencoder=3), source)
    ids = np.array(["cl3", "cl4"])

    result = featurizer.transform(source, ids)

    expected = encode_gene_expression(np.log2(source.view("gene_expression", ids) + 1), featurizer._encoder)
    assert result.concatenate().shape == (2, 512)
    assert set(result.blocks) == {"gene_expression"}
    np.testing.assert_allclose(result.concatenate(), expected, rtol=1e-5, atol=1e-6)
    assert featurizer.transform(source, np.array([], dtype=str)).concatenate().shape == (0, 512)
    restored = pickle_round_trip(featurizer)
    assert (restored._gene_list, restored._epochs) == (None, 3)
    np.testing.assert_allclose(restored.transform(source, ids).concatenate(), result.concatenate())


def test_dipk_transform_encodes_the_preprocessed_matrix_and_survives_pickling(recording_trainer) -> None:
    source = _source(n=3, unit="tpm")
    featurizer = _fit(DIPKGeneExpressionFeaturizer(epochs_autoencoder=1, patience_autoencoder=7), source)
    ids = np.array(["cl2"])

    matrix = featurizer.transform(source, ids).concatenate()

    expected = encode_gene_expression(_zscore(np.log2(source.view("gene_expression", ids) + 1)), featurizer._encoder)
    np.testing.assert_allclose(matrix, expected, rtol=1e-5, atol=1e-6)
    assert featurizer.transform(source, np.array([], dtype=str)).concatenate().shape == (0, 512)
    restored = pickle_round_trip(featurizer)
    assert (restored._epochs, restored._patience) == (1, 7)
    np.testing.assert_allclose(restored.transform(source, ids).concatenate(), matrix)


@pytest.mark.parametrize("make", [lambda: _ae(), DIPKGeneExpressionFeaturizer], ids=["ae", "dipk"])
def test_unfitted_transform_and_missing_holdout_raise(make) -> None:
    with pytest.raises(NotFittedError, match="must be fit before transform"):
        make().transform(_source(), np.array(["cl0"]))
    with pytest.raises(InvalidInputError, match="requires a usable early-stopping holdout"):
        make().fit(_source(), FitEntities(np.array(["cl0"])))
    with pytest.raises(InvalidInputError, match="requires a usable early-stopping holdout"):
        make().fit(_source(), FitEntities(np.array(["cl0"]), es_pairs=np.array([], dtype=str)))
    with pytest.raises(InvalidInputError, match="requires a usable early-stopping holdout"):
        make().fit(_source(), FitEntities(np.array([], dtype=str), es_pairs=np.array(["cl2"])))


def test_ae_gene_list_selects_genes_in_list_order_and_raises_when_genes_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording_trainer
) -> None:
    use_gene_lists(monkeypatch, tmp_path, {"mine": ["c", "a"], "bad": ["a", "absent"]})
    source = _source()

    featurizer = _fit(AEGeneExpressionFeaturizer(gene_list="mine"), source)

    expected = source.view("gene_expression", np.array(["cl0", "cl1"]))[:, [2, 0]]
    np.testing.assert_allclose(recording_trainer["train"], expected)
    assert featurizer._names == ("c", "a")
    with pytest.raises(InvalidInputError, match="lacks 1 of 2 genes in 'bad'"):
        _fit(AEGeneExpressionFeaturizer(gene_list="bad"), source)


def test_dipk_gene_list_selects_the_autoencoder_input_and_survives_pickling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording_trainer
) -> None:
    use_gene_lists(monkeypatch, tmp_path, {"mine": ["c", "a"]})
    source = _source(n=4)

    featurizer = _fit(DIPKGeneExpressionFeaturizer(gene_list="mine", epochs_autoencoder=1), source, es=("cl2", "cl3"))

    assert recording_trainer["train"].shape == (2, 2)
    restored = pickle_round_trip(featurizer)
    assert restored._gene_list == "mine"
    ids = np.array(["cl0", "cl1"])
    np.testing.assert_allclose(
        restored.transform(source, ids).concatenate(), featurizer.transform(source, ids).concatenate()
    )
