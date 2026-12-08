"""Tests for the dense single-view drug featurizers: view, fingerprints, ChemBERTa and SMILESVec.

Only the real weight downloads are ``network``-marked; the loaders are exercised offline with tiny stand-ins.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from drevalpy.components.featurizers.drug import chemberta, smilesvec
from drevalpy.components.featurizers.drug.chemberta import ChemBertaCheckpoint, ChemBertaFeaturizer, load_chemberta
from drevalpy.components.featurizers.drug.fingerprints import FingerprintsFeaturizer
from drevalpy.components.featurizers.drug.smilesvec import SmilesVecDrugFeaturizer
from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.components.featurizers.shared.view import ViewDrugFeaturizer
from drevalpy.data import artifacts
from drevalpy.data._synthetic_drugs import FINGERPRINT_BITS
from drevalpy.models.config.featurizer import FeaturizerConfig
from drevalpy.types.data.feature_source import FeatureSource, Side
from tests._feature_source import MockFeatureSource
from tests._import_shims import block_imports
from tests._round_trip import pickle_round_trip

_EMBEDDERS = [
    pytest.param(FingerprintsFeaturizer, "morgan_fingerprint", "fingerprints", ("fp1", "fp2"), id="fingerprints"),
    pytest.param(ChemBertaFeaturizer, "chemberta", "chemberta", ("e1", "e2"), id="chemberta"),
    pytest.param(SmilesVecDrugFeaturizer, "smilesvec", "smilesvec", ("v1", "v2"), id="smilesvec"),
]


def _fit_transform(featurizer, source: FeatureSource, ids: np.ndarray):
    return featurizer.fit(source, FitEntities(ids)).transform(source, ids)


@pytest.mark.parametrize("featurizer_cls", [p.values[0] for p in _EMBEDDERS])
def test_a_source_without_the_view_or_smiles_raises(featurizer_cls: type) -> None:
    source = MockFeatureSource({"d1": {"other": [1.0]}}, side=Side.DRUG)

    with pytest.raises(ValueError, match="no SMILES available"):
        _fit_transform(featurizer_cls(), source, np.array(["d1"]))


@pytest.mark.parametrize(("featurizer_cls", "view", "block", "names"), _EMBEDDERS)
def test_a_stored_view_is_read_and_named_after_the_featurizer(featurizer_cls, view, block, names) -> None:
    source = MockFeatureSource({"d1": {view: [0.1, 0.2]}}, meta_info={view: names}, side=Side.DRUG)
    ids = np.array(["d1"], dtype=str)

    result = _fit_transform(featurizer_cls(), source, ids)

    assert set(result.blocks) == {block}
    assert result.blocks[block].feature_names == names
    assert list(featurizer_cls.output_blocks({})) == [block]
    np.testing.assert_array_equal(result.concatenated, np.array([[0.1, 0.2]], dtype=np.float32))


@pytest.mark.parametrize(("featurizer_cls", "view", "block", "names"), _EMBEDDERS)
def test_a_stored_view_is_read_in_fitted_column_order(featurizer_cls, view, block, names) -> None:
    ids = np.array(["d1"], dtype=str)
    fitted = featurizer_cls().fit(
        MockFeatureSource({"d1": {view: [0.1, 0.2]}}, meta_info={view: names}, side=Side.DRUG), FitEntities(ids)
    )

    reordered = MockFeatureSource({"d1": {view: [0.2, 0.1]}}, meta_info={view: names[::-1]}, side=Side.DRUG)

    np.testing.assert_array_equal(
        fitted.transform(reordered, ids).concatenated, np.array([[0.1, 0.2]], dtype=np.float32)
    )


def test_view_drug_featurizer_passes_the_view_through() -> None:
    source = MockFeatureSource(
        {"d1": {"morgan_fingerprint": [1.0, 0.0]}, "d2": {"morgan_fingerprint": [0.0, 1.0]}},
        meta_info={"morgan_fingerprint": ("fp1", "fp2")},
        side=Side.DRUG,
    )
    ids = np.array(["d1", "d2"], dtype=str)

    result = _fit_transform(ViewDrugFeaturizer(), source, ids)

    assert set(result.blocks) == {"morgan_fingerprint"}
    assert result.blocks["morgan_fingerprint"].feature_names == ("fp1", "fp2")
    np.testing.assert_allclose(result.concatenated, [[1.0, 0.0], [0.0, 1.0]])


def test_fingerprints_report_a_missing_rdkit(monkeypatch: pytest.MonkeyPatch, smiles_only: MockFeatureSource) -> None:
    block_imports(monkeypatch, "rdkit")

    with pytest.raises(ImportError, match="rdkit is required"):
        _fit_transform(FingerprintsFeaturizer(n_bits=16), smiles_only, smiles_only.entity_ids()[:1])


def test_unusable_smiles_produce_nan_fingerprint_rows() -> None:
    source = MockFeatureSource(
        {},
        side=Side.DRUG,
        smiles={"ok": "CCO", "missing": None, "empty": "", "nan": float("nan"), "bad": "not a molecule"},
    )
    ids = source.entity_ids()

    matrix = _fit_transform(FingerprintsFeaturizer(n_bits=16), source, ids).concatenated

    assert matrix.shape == (5, 16)
    assert not np.isnan(matrix[0]).any()
    assert np.isnan(matrix[1:]).all()


def test_binary_and_count_fingerprints() -> None:
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": "CCCCCCCCCC"})
    ids = source.entity_ids()

    binary = _fit_transform(FingerprintsFeaturizer(n_bits=8), source, ids).concatenated
    counts = _fit_transform(FingerprintsFeaturizer(n_bits=8, use_counts=True), source, ids).concatenated

    assert set(np.unique(binary)) <= {0.0, 1.0}
    assert counts.sum() > binary.sum()


def test_fingerprints_read_the_stored_view_without_rdkit(
    monkeypatch: pytest.MonkeyPatch, drug_source: FeatureSource, drug_ids: np.ndarray, synthetic_dataset
) -> None:
    block_imports(monkeypatch, "rdkit")
    ids = drug_ids[:2]

    matrix = _fit_transform(FingerprintsFeaturizer(n_bits=FINGERPRINT_BITS), drug_source, ids).concatenated

    np.testing.assert_array_equal(matrix, FeatureSource(synthetic_dataset, "drug").view("morgan_fingerprint", ids))


def test_fingerprints_at_the_defaults_compute_instead_of_reading_narrower_recorded_ones(
    drug_source: FeatureSource, drug_ids: np.ndarray
) -> None:
    matrix = _fit_transform(FingerprintsFeaturizer(), drug_source, drug_ids[:2]).concatenated

    assert matrix.shape == (2, 2048)


def test_fitted_fingerprints_pickle_and_transform_identically(drug_source: FeatureSource, drug_ids: np.ndarray) -> None:
    ids = drug_ids
    fitted = FingerprintsFeaturizer().fit(drug_source, FitEntities(ids))

    restored = pickle_round_trip(fitted)

    np.testing.assert_array_equal(
        restored.transform(drug_source, ids).concatenated, fitted.transform(drug_source, ids).concatenated
    )


class _TinyTokenizer:
    """Stand-in for the Hugging Face tokenizer: one token id ``1..n`` per SMILES character."""

    def __init__(self) -> None:
        self.max_lengths: list[int] = []

    def __call__(self, smiles: str, *, return_tensors: str, truncation: bool, max_length: int) -> dict:
        assert (return_tensors, truncation) == ("pt", True)
        self.max_lengths.append(max_length)
        return {"input_ids": torch.arange(1, min(len(smiles), max_length) + 1).unsqueeze(0)}


class _TinyModel:
    """Stand-in for the encoder: hidden states ``(token id, 1)`` per token, so pooling is predictable."""

    config = SimpleNamespace(hidden_size=2)

    def __init__(self) -> None:
        self.evaluating = False

    def eval(self) -> _TinyModel:
        self.evaluating = True
        return self

    def __call__(self, input_ids: torch.Tensor) -> SimpleNamespace:
        hidden = torch.stack([input_ids.float(), torch.ones_like(input_ids, dtype=torch.float32)], dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def tiny_chemberta(monkeypatch: pytest.MonkeyPatch) -> tuple[_TinyTokenizer, _TinyModel]:
    """Stand in for ``load_chemberta``; the checkpoints it is asked for are kept on the model as ``loaded``."""
    tokenizer, model = _TinyTokenizer(), _TinyModel()
    model.loaded = []

    def load(checkpoint: ChemBertaCheckpoint) -> tuple[_TinyTokenizer, _TinyModel]:
        model.loaded.append(checkpoint)
        return tokenizer, model

    monkeypatch.setattr(chemberta, "load_chemberta", load)
    return tokenizer, model


def _smiles_lengths(source: FeatureSource, ids: np.ndarray) -> list[int]:
    smiles = source.smiles(ids)
    assert smiles is not None
    return [len(smi) for smi in smiles]


def test_chemberta_rejects_an_unknown_pooling() -> None:
    with pytest.raises(ValueError, match="'not-a-strategy' is not a valid Pooling"):
        ChemBertaFeaturizer(pooling="not-a-strategy")


def test_chemberta_defaults_to_the_zinc_checkpoint_without_tuning_it() -> None:
    assert ChemBertaFeaturizer().settings == {
        "checkpoint": ChemBertaCheckpoint.ZINC_BASE_V1,
        "pooling": "mean",
        "max_length": 256,
    }
    assert ChemBertaCheckpoint.ZINC_BASE_V1 == "seyonec/ChemBERTa-zinc-base-v1"
    assert "checkpoint" not in ChemBertaFeaturizer.get_hyperparameter_space()


def test_chemberta_rejects_an_unknown_checkpoint() -> None:
    with pytest.raises(ValueError, match="'seyonec/no-such-model' is not a valid ChemBertaCheckpoint"):
        ChemBertaFeaturizer(checkpoint="seyonec/no-such-model")


def test_a_preset_selects_the_checkpoint_by_its_hub_model_id() -> None:
    raw = yaml.safe_load("name: chemberta\noptions:\n  checkpoint: seyonec/PubChem10M_SMILES_BPE_450k\n")

    featurizer = FeaturizerConfig.parse(raw, "drug").create_instance()

    assert featurizer.settings["checkpoint"] is ChemBertaCheckpoint.PUBCHEM10M_BPE_450K
    recorded = json.loads(json.dumps(featurizer.settings))
    assert recorded["checkpoint"] == "seyonec/PubChem10M_SMILES_BPE_450k"
    assert ChemBertaFeaturizer(**recorded).settings == featurizer.settings


@pytest.mark.parametrize(
    ("recorded", "reader", "reads"),
    [
        pytest.param(ChemBertaCheckpoint.ZINC_BASE_V1, ChemBertaCheckpoint.ZINC_BASE_V1, True, id="zinc-reads-zinc"),
        pytest.param(
            ChemBertaCheckpoint.ZINC_BASE_V1, ChemBertaCheckpoint.PUBCHEM10M_BPE_450K, False, id="pubchem-skips-zinc"
        ),
        pytest.param(
            ChemBertaCheckpoint.PUBCHEM10M_BPE_450K, ChemBertaCheckpoint.ZINC_BASE_V1, False, id="zinc-skips-pubchem"
        ),
        pytest.param(
            ChemBertaCheckpoint.PUBCHEM10M_BPE_450K,
            ChemBertaCheckpoint.PUBCHEM10M_BPE_450K,
            True,
            id="pubchem-reads-pubchem",
        ),
        pytest.param(None, ChemBertaCheckpoint.ZINC_BASE_V1, True, id="zinc-reads-shipped"),
        pytest.param(None, ChemBertaCheckpoint.PUBCHEM10M_BPE_450K, False, id="pubchem-skips-shipped"),
    ],
)
def test_a_precomputed_view_is_read_only_with_its_own_checkpoint(recorded, reader, reads) -> None:
    settings = (
        None
        if recorded is None
        else {"chemberta": json.loads(json.dumps(ChemBertaFeaturizer(checkpoint=recorded).settings))}
    )
    source = MockFeatureSource({"d1": {"chemberta": [0.1, 0.2]}}, side=Side.DRUG, settings=settings)

    assert ChemBertaFeaturizer(checkpoint=reader).reads_view(source) is reads


@pytest.mark.parametrize("checkpoint", list(ChemBertaCheckpoint))
def test_chemberta_embeds_with_the_configured_checkpoint(
    tiny_chemberta, smiles_only: MockFeatureSource, checkpoint: ChemBertaCheckpoint
) -> None:
    _, model = tiny_chemberta

    _fit_transform(ChemBertaFeaturizer(checkpoint=checkpoint.value), smiles_only, smiles_only.entity_ids()[:1])

    assert model.loaded == [checkpoint]


@pytest.mark.parametrize(
    ("pooling", "expected"),
    [
        ("mean", lambda n: [(n + 1) / 2, 1.0]),
        ("cls", lambda n: [1.0, 1.0]),
        ("max", lambda n: [float(n), 1.0]),
    ],
)
def test_chemberta_embeds_each_drug_with_the_configured_pooling(
    tiny_chemberta, smiles_only: MockFeatureSource, pooling, expected
) -> None:
    ids = smiles_only.entity_ids()[:2]

    matrix = _fit_transform(ChemBertaFeaturizer(pooling=pooling, max_length=256), smiles_only, ids).concatenated

    assert matrix.shape == (2, 2)
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix, [expected(n) for n in _smiles_lengths(smiles_only, ids)])


def test_chemberta_truncates_to_max_length_and_fills_unknown_drugs_with_nan(
    tiny_chemberta, smiles_only: MockFeatureSource
) -> None:
    tokenizer, _ = tiny_chemberta
    ids = np.array([smiles_only.entity_ids()[0], "not-a-drug"])

    matrix = _fit_transform(ChemBertaFeaturizer(pooling="max", max_length=3), smiles_only, ids).concatenated

    assert tokenizer.max_lengths == [3]
    np.testing.assert_allclose(matrix[0], [3.0, 1.0])
    assert matrix.shape == (2, 2)
    assert np.isnan(matrix[1]).all()


def test_chemberta_transforms_no_drugs_to_an_empty_block(tiny_chemberta, smiles_only: MockFeatureSource) -> None:
    ids = np.array([], dtype=str)

    assert _fit_transform(ChemBertaFeaturizer(), smiles_only, ids).concatenated.shape == (0, 2)


@pytest.fixture
def stub_chemberta_weights(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[SimpleNamespace]:
    """Stand in for ``transformers`` and the artifact download; ``load_chemberta`` is cached, so reset it around."""
    calls = SimpleNamespace(tokenizer=[], model=[], tokenizer_obj=_TinyTokenizer(), model_obj=_TinyModel())

    def tokenizer_from_pretrained(path: str, **kwargs: object) -> _TinyTokenizer:
        calls.tokenizer.append((path, kwargs))
        return calls.tokenizer_obj

    def model_from_pretrained(path: str, **kwargs: object) -> _TinyModel:
        calls.model.append((path, kwargs))
        return calls.model_obj

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=tokenizer_from_pretrained)
    transformers.AutoModel = SimpleNamespace(from_pretrained=model_from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    calls.artifacts = []

    def get_artifact_dir(name: str, filenames: object) -> object:
        calls.artifacts.append(name)
        return tmp_path

    monkeypatch.setattr(artifacts, "get_artifact_dir", get_artifact_dir)
    calls.directory = str(tmp_path)
    load_chemberta.cache_clear()
    yield calls
    load_chemberta.cache_clear()


def test_load_chemberta_loads_the_local_artifact_once_and_puts_the_model_in_eval_mode(stub_chemberta_weights) -> None:
    calls = stub_chemberta_weights

    first = load_chemberta(ChemBertaCheckpoint.ZINC_BASE_V1)
    second = load_chemberta(ChemBertaCheckpoint.ZINC_BASE_V1)

    assert first == (calls.tokenizer_obj, calls.model_obj) == second
    assert calls.model_obj.evaluating
    assert calls.artifacts == ["chemberta_zinc_base_v1_761d6a1"]
    assert calls.tokenizer == [(calls.directory, {"local_files_only": True})]
    assert calls.model == [(calls.directory, {"local_files_only": True})]


def test_load_chemberta_fetches_each_checkpoint_from_its_pinned_artifact(stub_chemberta_weights) -> None:
    calls = stub_chemberta_weights

    for checkpoint in ChemBertaCheckpoint:
        load_chemberta(checkpoint)
        load_chemberta(checkpoint)

    assert calls.artifacts == [
        "chemberta_zinc_base_v1_761d6a1",
        "pubchem10m_smiles_bpe_450k_c18fccd",
        "chemberta_zinc250k_v2_40k_460f884",
    ]


def test_load_chemberta_wraps_unexpected_failures_with_guidance(
    monkeypatch: pytest.MonkeyPatch, stub_chemberta_weights
) -> None:
    def broken(name: str, filenames: object) -> None:
        raise ValueError("corrupt weights")

    monkeypatch.setattr(artifacts, "get_artifact_dir", broken)

    with pytest.raises(RuntimeError, match="Could not load ChemBERTa weights.*corrupt weights.*DREVALPY_ARTIFACTS_URI"):
        load_chemberta(ChemBertaCheckpoint.ZINC_BASE_V1)


def test_load_chemberta_lets_runtime_and_import_errors_through(
    monkeypatch: pytest.MonkeyPatch, stub_chemberta_weights
) -> None:
    error = RuntimeError("download failed")

    def failing(name: str, filenames: object) -> None:
        raise error

    monkeypatch.setattr(artifacts, "get_artifact_dir", failing)

    with pytest.raises(type(error)) as raised:
        load_chemberta(ChemBertaCheckpoint.ZINC_BASE_V1)

    assert raised.value is error


def test_load_chemberta_reports_missing_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    load_chemberta.cache_clear()
    block_imports(monkeypatch, "transformers")

    with pytest.raises(ImportError, match="transformers and torch are required"):
        load_chemberta(ChemBertaCheckpoint.ZINC_BASE_V1)

    load_chemberta.cache_clear()


@pytest.mark.network
@pytest.mark.parametrize("checkpoint", list(ChemBertaCheckpoint))
def test_chemberta_embeds_dataset_smiles(smiles_only: MockFeatureSource, checkpoint: ChemBertaCheckpoint) -> None:
    ids = smiles_only.entity_ids()[:2]

    matrix = _fit_transform(ChemBertaFeaturizer(checkpoint=checkpoint, max_length=64), smiles_only, ids).concatenated

    assert matrix.shape[0] == 2
    assert matrix.dtype == np.float32


@pytest.fixture
def word2vec_file(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Stand in for the model download with a plain-text Word2Vec file of two 2-dimensional words."""
    (tmp_path / smilesvec._SMILESVEC_MODEL_FILE).write_text("2 2\nAB 1.0 3.0 \nBC 3.0 5.0\n", encoding="utf-8")
    monkeypatch.setattr(smilesvec, "get_artifact", lambda name: tmp_path / name)


def test_smilesvec_averages_the_kmer_vectors_of_each_drug(word2vec_file) -> None:
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": "ABCD", "d2": "XXXX", "d3": None})
    ids = np.array(["d1", "d2", "d3"])

    matrix = _fit_transform(SmilesVecDrugFeaturizer(k=2), source, ids).concatenated

    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix[0], [2.0, 4.0])
    np.testing.assert_allclose(matrix[1], [0.0, 0.0])
    assert np.isnan(matrix[2]).all()


def test_smilesvec_embeds_a_smiles_shorter_than_k_as_one_word(word2vec_file) -> None:
    source = MockFeatureSource({}, side=Side.DRUG, smiles={"d1": "AB"})

    matrix = _fit_transform(SmilesVecDrugFeaturizer(k=8), source, source.entity_ids()).concatenated

    np.testing.assert_allclose(matrix, [[1.0, 3.0]])


@pytest.mark.network
def test_smilesvec_embeds_dataset_smiles(smiles_only: MockFeatureSource) -> None:
    ids = smiles_only.entity_ids()[:2]

    matrix = _fit_transform(SmilesVecDrugFeaturizer(), smiles_only, ids).concatenated

    assert matrix.shape[0] == 2
    assert matrix.dtype == np.float32


@pytest.mark.parametrize(
    ("featurizer", "view", "recorded", "reads"),
    [
        (FingerprintsFeaturizer(), "morgan_fingerprint", None, True),
        (FingerprintsFeaturizer(n_bits=1024), "morgan_fingerprint", None, False),
        (FingerprintsFeaturizer(radius=3), "morgan_fingerprint", None, False),
        (FingerprintsFeaturizer(use_chirality=True), "morgan_fingerprint", None, False),
        (FingerprintsFeaturizer(use_counts=True), "morgan_fingerprint", None, False),
        (
            FingerprintsFeaturizer(),
            "morgan_fingerprint",
            {"radius": 2, "n_bits": 2048, "use_chirality": False, "use_counts": False},
            True,
        ),
        (
            FingerprintsFeaturizer(n_bits=512),
            "morgan_fingerprint",
            {"radius": 2, "n_bits": 2048, "use_chirality": False, "use_counts": False},
            False,
        ),
        (
            FingerprintsFeaturizer(n_bits=1024),
            "morgan_fingerprint",
            {"radius": 2, "n_bits": 1024, "use_chirality": False, "use_counts": False},
            True,
        ),
        (SmilesVecDrugFeaturizer(), "smilesvec", None, True),
        (SmilesVecDrugFeaturizer(k=4), "smilesvec", None, False),
        (ChemBertaFeaturizer(pooling="cls"), "chemberta", None, False),
        (ChemBertaFeaturizer(max_length=64), "chemberta", None, False),
    ],
    ids=[
        "unrecorded",
        "unrecorded-other-n_bits",
        "unrecorded-other-radius",
        "unrecorded-chirality",
        "unrecorded-counts",
        "same-settings",
        "other-n_bits",
        "recorded-other-n_bits",
        "smilesvec-unrecorded",
        "smilesvec-unrecorded-other-k",
        "chemberta-unrecorded-other-pooling",
        "chemberta-unrecorded-other-max_length",
    ],
)
def test_the_view_is_read_only_when_built_with_the_featurizers_settings(featurizer, view, recorded, reads) -> None:
    source = MockFeatureSource(
        {"d1": {view: [0.1, 0.2]}},
        meta_info={view: ("a", "b")},
        side=Side.DRUG,
        settings=None if recorded is None else {view: recorded},
    )

    assert featurizer.reads_view(source) is reads
    assert featurizer.reads_view(MockFeatureSource({"d1": {"other": [1.0]}}, side=Side.DRUG)) is False


def test_a_preset_selects_the_zinc250k_checkpoint() -> None:
    raw = yaml.safe_load("name: chemberta\noptions:\n  checkpoint: seyonec/ChemBERTa_zinc250k_v2_40k\n")

    featurizer = FeaturizerConfig.parse(raw, "drug").create_instance()

    assert featurizer.settings["checkpoint"] is ChemBertaCheckpoint.ZINC250K_V2_40K
