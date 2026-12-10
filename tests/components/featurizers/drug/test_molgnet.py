"""Tests for the MolGNet drug featurizers; only the checkpoint load is network-bound."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from upath import UPath

import drevalpy.components.featurizers.drug.molgnet as molgnet_module
from drevalpy.components.featurizers.drug.molgnet import MolGNetDrugFeaturizer, _compute_molgnet_embedding
from drevalpy.components.featurizers.drug.molgnet_pooled import (
    MolGNetPooledFeaturizer,
    Pooling,
    molgnet_feature_names,
    pool_molgnet,
)
from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import Side
from tests._feature_source import MockFeatureSource
from tests._import_shims import block_imports

_D1 = np.arange(6, dtype=np.float32).reshape(2, 3)
_D2 = np.array([[1.0, -2.0, 4.0], [3.0, 0.0, -1.0], [-5.0, 8.0, 2.0]], dtype=np.float32)
_IDS = np.array(["d1", "d2"], dtype=str)
_SMILES = {"d1": "CCO", "d2": "CCN"}


def _smiles_source() -> MockFeatureSource:
    return MockFeatureSource({}, side=Side.DRUG, smiles=_SMILES)


def _record_embeddings(
    monkeypatch: pytest.MonkeyPatch, embeddings: dict[str, np.ndarray | None] | None = None
) -> list[str]:
    """Serve ``_D1`` for ``CCO``, ``_D2`` for ``CCN`` (or the given embedding per SMILES), recording the calls."""
    served = {"CCO": _D1, "CCN": _D2} if embeddings is None else embeddings
    calls: list[str] = []

    def compute(smiles: str) -> np.ndarray | None:
        calls.append(smiles)
        return served.get(smiles, _D1)

    monkeypatch.setattr(molgnet_module, "_compute_molgnet_embedding", compute)
    return calls


def test_molgnet_returns_one_ragged_tensor_per_drug(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch)
    source = _smiles_source()

    result = MolGNetDrugFeaturizer().fit(source, FitEntities(_IDS)).transform(source, _IDS)

    assert set(result.blocks) == {"molgnet_features"}
    block = result.blocks["molgnet_features"]
    assert block.format is FeatureFormat.RAGGED_SEQUENCE
    assert block.values.shape == (2,)
    np.testing.assert_allclose(block.values[0], _D1)
    np.testing.assert_allclose(block.values[1], _D2)
    assert MolGNetDrugFeaturizer.output_blocks({}) == {"molgnet_features": FeatureFormat.RAGGED_SEQUENCE}


def test_molgnet_computes_drugs_it_was_not_fitted_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch)
    source = _smiles_source()
    featurizer = MolGNetDrugFeaturizer().fit(source, FitEntities(_IDS[:1]))

    values = featurizer.transform(source, _IDS[1:]).blocks["molgnet_features"].values

    assert values.shape == (1,)
    np.testing.assert_allclose(values[0], _D2)


def test_molgnet_keeps_one_matrix_per_drug_when_every_drug_has_the_same_atom_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _record_embeddings(monkeypatch, {"CCO": _D1, "CCN": _D1 + 10})

    values = MolGNetDrugFeaturizer().transform(_smiles_source(), _IDS).blocks["molgnet_features"].values

    assert values.shape == (2,)
    assert values.dtype == object
    np.testing.assert_allclose(values[0], _D1)
    np.testing.assert_allclose(values[1], _D1 + 10)


def test_molgnet_reads_no_view() -> None:
    assert MolGNetDrugFeaturizer.views({}) == ()
    assert MolGNetDrugFeaturizer.source_views == ("canonical_smiles",)


def test_molgnet_without_smiles_raises_a_key_error() -> None:
    source = MockFeatureSource({"d1": {"other": [1.0]}}, side=Side.DRUG)
    featurizer = MolGNetDrugFeaturizer().fit(source, FitEntities(_IDS[:1]))

    with pytest.raises(KeyError, match="computing it from the SMILES failed"):
        featurizer.transform(source, _IDS[:1])


def test_molgnet_does_not_compute_a_missing_smiles(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_embeddings(monkeypatch)
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": float("nan")})

    with pytest.raises(KeyError, match="'d1'"):
        MolGNetDrugFeaturizer().transform(source, _IDS[:1])
    assert calls == []


def test_molgnet_compute_embedding_rejects_an_unparseable_smiles() -> None:
    assert _compute_molgnet_embedding("not-a-smiles") is None


@pytest.mark.parametrize(
    ("blocked", "message"), [("torch", "torch and torch_geometric are required"), ("rdkit", "rdkit is required")]
)
def test_molgnet_compute_embedding_names_the_missing_dependency(
    monkeypatch: pytest.MonkeyPatch, blocked: str, message: str
) -> None:
    block_imports(monkeypatch, blocked)

    with pytest.raises(ImportError, match=message):
        _compute_molgnet_embedding("CCO")


def test_the_molgnet_network_module_names_the_missing_rdkit_on_import(monkeypatch: pytest.MonkeyPatch) -> None:
    module_name = "drevalpy.components.featurizers.drug._molgnet_network"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    block_imports(monkeypatch, "rdkit")

    with pytest.raises(ImportError, match="Please install rdkit package for MolGNet featurizer") as caught:
        importlib.import_module(module_name)

    assert isinstance(caught.value.__cause__, ImportError)


def test_molgnet_computes_every_drug_from_its_smiles(
    monkeypatch: pytest.MonkeyPatch, smiles_only: MockFeatureSource
) -> None:
    calls = _record_embeddings(monkeypatch)
    drug_ids = smiles_only.entity_ids()[:2]
    featurizer = MolGNetDrugFeaturizer().fit(smiles_only, FitEntities(drug_ids))
    assert calls == []

    values = featurizer.transform(smiles_only, drug_ids).blocks["molgnet_features"].values

    smiles = smiles_only.smiles(drug_ids)
    assert smiles is not None
    assert calls == list(smiles)
    np.testing.assert_allclose(np.asarray(values[0], dtype=np.float32), _D1)


@pytest.fixture(scope="module")
def random_molgnet(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, UPath]]:
    """A randomly initialised MolGNet, as the state dict it was built from and as saved checkpoints.

    :returns: The state dict and, per checkpoint format, the file the featurizer's loader is pointed at.
    """
    import torch

    from drevalpy.components.featurizers.drug._molgnet_network import MolGNet

    torch.manual_seed(0)
    state_dict = MolGNet(num_layer=5, emb_dim=768, heads=12, num_message_passing=3, drop_ratio=0.0).state_dict()
    directory = UPath(tmp_path_factory.mktemp("molgnet"))
    paths = {"plain": directory / "plain.pt", "wrapped": directory / "wrapped.pt"}
    torch.save(state_dict, str(paths["plain"]))
    torch.save({"state_dict": state_dict, "epoch": 3}, str(paths["wrapped"]))
    return state_dict, paths


@pytest.mark.slow
class TestComputeEmbeddingFromCheckpoint:
    """``_compute_molgnet_embedding`` against a random checkpoint, so no download is needed."""

    @pytest.fixture(autouse=True)
    def _fresh_model(self) -> Iterator[None]:
        molgnet_module._load_molgnet.cache_clear()
        yield
        molgnet_module._load_molgnet.cache_clear()

    @staticmethod
    def _expected(state_dict: dict[str, Any], smiles: str) -> np.ndarray:
        import torch
        from rdkit import Chem

        from drevalpy.components.featurizers.drug._molgnet_network import MolGNet, mol_to_graph_data_obj_complex

        model = MolGNet(num_layer=5, emb_dim=768, heads=12, num_message_passing=3, drop_ratio=0.0)
        model.load_state_dict(state_dict)
        model.eval()
        with torch.no_grad():
            return model(mol_to_graph_data_obj_complex(Chem.MolFromSmiles(smiles))).numpy()

    @pytest.mark.parametrize("checkpoint_format", ["plain", "wrapped"])
    def test_either_checkpoint_format_gives_one_768_wide_row_per_atom(
        self, monkeypatch: pytest.MonkeyPatch, random_molgnet, checkpoint_format: str
    ) -> None:
        state_dict, paths = random_molgnet
        monkeypatch.setattr(molgnet_module, "get_artifact", lambda name: paths[checkpoint_format])

        embedding = _compute_molgnet_embedding("CCO")

        assert embedding is not None
        assert embedding.shape == (3, 768)
        assert np.isfinite(embedding).all()
        np.testing.assert_allclose(embedding, self._expected(state_dict, "CCO"), rtol=1e-4, atol=1e-5)

    def test_the_featurizer_computes_the_embeddings_with_it(
        self, monkeypatch: pytest.MonkeyPatch, random_molgnet
    ) -> None:
        state_dict, paths = random_molgnet
        monkeypatch.setattr(molgnet_module, "get_artifact", lambda name: paths["plain"])
        source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": "CCO"})

        values = MolGNetDrugFeaturizer().transform(source, _IDS[:1]).blocks["molgnet_features"].values

        np.testing.assert_allclose(values[0], self._expected(state_dict, "CCO"), rtol=1e-4, atol=1e-5)

    def test_loading_the_network_leaves_the_global_random_state_as_it_was(
        self, monkeypatch: pytest.MonkeyPatch, random_molgnet
    ) -> None:
        import torch

        _, paths = random_molgnet
        monkeypatch.setattr(molgnet_module, "get_artifact", lambda name: paths["plain"])
        before = torch.get_rng_state()

        molgnet_module._load_molgnet()

        assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.network
def test_molgnet_computes_an_embedding_from_the_checkpoint() -> None:
    embedding = _compute_molgnet_embedding("CCO")
    assert embedding is not None
    assert embedding.shape == (3, 768)


@pytest.mark.parametrize(
    ("pooling", "expected"),
    [
        ("mean_max", np.concatenate([_D2.mean(axis=0), _D2.max(axis=0)])),
        ("mean", _D2.mean(axis=0)),
        ("max", _D2.max(axis=0)),
    ],
)
def test_pool_molgnet_reductions(pooling: str, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(pool_molgnet(_D2, pooling), expected)


def test_unknown_pooling_is_rejected_by_the_function_and_the_constructor() -> None:
    with pytest.raises(ValueError, match="'sum' is not a valid Pooling"):
        pool_molgnet(_D2, "sum")
    with pytest.raises(ValueError, match="'median' is not a valid Pooling"):
        MolGNetPooledFeaturizer(pooling="median")


def test_the_pooled_hyperparameter_space_lists_every_pooling() -> None:
    space = MolGNetPooledFeaturizer.get_hyperparameter_space()["pooling"]

    assert space["choices"] == [pooling.value for pooling in Pooling]
    assert space["default"] == "mean_max"


def test_pooled_transform_pools_every_drug(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch)
    source = _smiles_source()
    featurizer = MolGNetPooledFeaturizer(pooling="max").fit(source, FitEntities(_IDS))

    matrix = featurizer.transform(source, _IDS).concatenated

    assert matrix.shape == (2, 3)
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix[1], pool_molgnet(_D2, "max"))
    assert featurizer.transform(source, np.array([], dtype=str)).concatenated.shape[0] == 0


def test_pooled_transform_emits_one_named_numeric_block(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch)
    source = _smiles_source()

    blocks = MolGNetPooledFeaturizer().fit(source, FitEntities(_IDS)).transform(source, _IDS).blocks

    assert set(blocks) == {"molgnet_pooled"}
    assert blocks["molgnet_pooled"].format is FeatureFormat.NUMERIC_MATRIX
    assert blocks["molgnet_pooled"].feature_names == molgnet_feature_names(6, "mean_max")
    assert list(MolGNetPooledFeaturizer.output_blocks({})) == ["molgnet_pooled"]


def test_equal_atom_counts_still_pool_per_drug_and_unfitted_drugs_are_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch, {"a": _D1, "b": _D1 + 10, "c": _D2})
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"a": "a", "b": "b", "c": "c"})
    featurizer = MolGNetPooledFeaturizer(pooling="mean").fit(source, FitEntities(np.array(["a", "b"])))

    matrix = featurizer.transform(source, np.array(["a", "b", "c"])).concatenated

    np.testing.assert_array_equal(matrix[:2], np.stack([_D1.mean(axis=0), (_D1 + 10).mean(axis=0)]))
    np.testing.assert_array_equal(matrix[2], _D2.mean(axis=0))


def test_pooled_computes_the_embeddings_from_the_smiles(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_embeddings(monkeypatch)
    source = _smiles_source()
    featurizer = MolGNetPooledFeaturizer(pooling="mean").fit(source, FitEntities(_IDS))
    assert calls == []

    np.testing.assert_array_equal(featurizer.transform(source, np.array(["d1"])).concatenated[0], _D1.mean(axis=0))
    assert calls == ["CCO"]


def test_pooled_unavailable_drug_raises_a_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _record_embeddings(monkeypatch, {"CCN": None})
    source = _smiles_source()
    fitted = MolGNetPooledFeaturizer().fit(source, FitEntities(np.array(["d1"])))
    with pytest.raises(KeyError, match="d2"):
        fitted.transform(source, np.array(["d2"]))


def test_molgnet_flags_the_drugs_without_a_smiles_as_unusable() -> None:
    ids = np.array(["d1", "d2", "d3"], dtype=str)
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": "CCO", "d2": "", "d3": float("nan")})

    assert MolGNetDrugFeaturizer().valid_mask(source, ids).tolist() == [True, False, False]


def test_molgnet_keeps_every_drug_of_a_source_without_smiles() -> None:
    source = MockFeatureSource({"d1": {"other": [1.0]}}, side=Side.DRUG)

    assert MolGNetDrugFeaturizer().valid_mask(source, _IDS).all()
