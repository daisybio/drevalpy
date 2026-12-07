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


@pytest.mark.parametrize(("unit", "log_applied"), [("log2_tpm_plus_1", False), ("TPM", True)])
@pytest.mark.parametrize(("make", "preprocess"), _VARIANTS)
def test_log2_applies_only_to_linear_units(recording_trainer, make, preprocess, unit, log_applied) -> None:
    source = _source(unit=unit)

    _fit(make(), source)

    raw = source.view("gene_expression", np.array(["cl0", "cl1"]))
    np.testing.assert_allclose(recording_trainer["train"], preprocess(np.log2(raw + 1) if log_applied else raw))


@pytest.mark.parametrize(("make", "preprocess"), _VARIANTS)
def test_log2_clips_negative_linear_values_to_zero(recording_trainer, make, preprocess) -> None:
    source = _UnitSource(
        "tpm",
        features={f"cl{i}": {"gene_expression": np.array([-1.0, 0.0, 3.0, 7.0 + i])} for i in range(3)},
        meta_info={"gene_expression": _GENES},
    )

    _fit(make(), source)

    raw = source.view("gene_expression", np.array(["cl0", "cl1"]))
    np.testing.assert_allclose(recording_trainer["train"], preprocess(np.log2(np.clip(raw, 0.0, None) + 1)))


def test_dipk_reads_the_expression_unit_from_a_real_dataset(recording_trainer) -> None:
    dataset = synthetic_model_dataset(n_features_per_view=4)
    dataset.mdata.mod["gene_expression"].uns["expression_unit"] = "tpm"
    ids = np.array(["cl1", "cl2"])
    source = FeatureSource(dataset, "sample")

    DIPKGeneExpressionFeaturizer().fit(source, FitEntities(ids, es_pairs=ids))

    raw = source.view("gene_expression", ids)
    np.testing.assert_allclose(recording_trainer["train"], _zscore(np.log2(raw + 1)), rtol=1e-5)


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
    assert result.concatenated.shape == (2, 512)
    assert set(result.blocks) == {"gene_expression"}
    np.testing.assert_allclose(result.concatenated, expected, rtol=1e-5, atol=1e-6)
    assert featurizer.transform(source, np.array([], dtype=str)).concatenated.shape == (0, 512)
    restored = pickle_round_trip(featurizer)
    assert (restored._gene_list, restored._epochs) == (None, 3)
    np.testing.assert_allclose(restored.transform(source, ids).concatenated, result.concatenated)


def test_dipk_transform_encodes_the_preprocessed_matrix_and_survives_pickling(recording_trainer) -> None:
    source = _source(n=3, unit="tpm")
    featurizer = _fit(DIPKGeneExpressionFeaturizer(epochs_autoencoder=1, patience_autoencoder=7), source)
    ids = np.array(["cl2"])

    matrix = featurizer.transform(source, ids).concatenated

    expected = encode_gene_expression(_zscore(np.log2(source.view("gene_expression", ids) + 1)), featurizer._encoder)
    np.testing.assert_allclose(matrix, expected, rtol=1e-5, atol=1e-6)
    assert featurizer.transform(source, np.array([], dtype=str)).concatenated.shape == (0, 512)
    restored = pickle_round_trip(featurizer)
    assert (restored._epochs, restored._patience) == (1, 7)
    np.testing.assert_allclose(restored.transform(source, ids).concatenated, matrix)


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


def test_ae_gene_list_selects_genes_in_list_order_and_keeps_those_the_view_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording_trainer, caplog: pytest.LogCaptureFixture
) -> None:
    use_gene_lists(monkeypatch, tmp_path, {"mine": ["c", "a"], "bad": ["a", "absent"]})
    source = _source()

    featurizer = _fit(AEGeneExpressionFeaturizer(gene_list="mine"), source)

    expected = source.view("gene_expression", np.array(["cl0", "cl1"]))[:, [2, 0]]
    np.testing.assert_allclose(recording_trainer["train"], expected)
    assert featurizer._names == ("c", "a")
    assert _fit(AEGeneExpressionFeaturizer(gene_list="bad"), source)._names == ("a",)
    assert "lacks 1 of 2 genes in 'bad'" in caplog.text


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
        restored.transform(source, ids).concatenated, featurizer.transform(source, ids).concatenated
    )
