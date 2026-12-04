"""The built-in model zoo and external zoo YAML loading under :mod:`drevalpy.models.zoo`."""

from __future__ import annotations

import shutil

import pytest
from pydantic import ValidationError

from drevalpy.errors import UnknownNameError
from drevalpy.models import DRPModel, ModelSpec, zoo
from drevalpy.models.config import ModelConfig
from drevalpy.models.zoo import (
    list_zoo_names,
    load_external_zoo_file,
    zoo_registry,
)
from drevalpy.registry.predictor import predictor_registry
from drevalpy.types.enums import EarlyStopping, ModelScope

LITERATURE_ZOO_NAMES = [
    "DrugGNN",
    "PharmaFormer",
    "DIPK",
    "MOLIR",
    "SuperFELTR",
    "Precily",
    "SRMF",
    "SimpleNeuralNetwork",
    "MultiViewNeuralNetwork",
    "SparseGO",
    "EnsembleMF",
    "PaccMann",
    "SingleDrugMorgoth",
]

BLOCK_ZOO_NAMES = set(LITERATURE_ZOO_NAMES) - {
    "SimpleNeuralNetwork",
    "MultiViewNeuralNetwork",
    "MOLIR",
    "SuperFELTR",
    "SingleDrugMorgoth",
}


def test_every_builtin_zoo_file_is_listed() -> None:
    assert list_zoo_names(include_external=False) == sorted(path.stem for path in zoo._BUILTIN_ZOO_DIR.glob("*.yaml"))


def test_a_builtin_preset_that_fails_validation_is_skipped_with_a_warning(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    shutil.copy(zoo._BUILTIN_ZOO_DIR / "Ridge.yaml", tmp_path / "Ridge.yaml")
    (tmp_path / "Broken.yaml").write_text("name: Broken\npredictor:\n  name: noSuchPredictor\n")
    monkeypatch.setattr(zoo, "_BUILTIN_ZOO_DIR", tmp_path)

    with caplog.at_level("WARNING", logger="drevalpy"):
        entries = zoo._load_builtin_entries()

    assert list(entries) == ["Ridge"]
    assert "Broken.yaml" in caplog.text


def test_scope_listing_partitions_the_zoo() -> None:
    single = list_zoo_names(include_external=False, scope=ModelScope.SINGLE_DRUG)
    multi = list_zoo_names(include_external=False, scope="multi_drug")

    assert set(single) == {
        "SingleDrugElasticNet",
        "SingleDrugKNN",
        "SingleDrugMorgoth",
        "SingleDrugRandomForest",
        "MOLIR",
        "SuperFELTR",
    }
    assert set(single).isdisjoint(multi)
    assert set(single) | set(multi) == set(list_zoo_names(include_external=False))
    assert all(zoo.get(name).scope == ModelScope.SINGLE_DRUG for name in single)
    assert all(ModelSpec.from_name(name).config.scope is ModelScope.MULTI_DRUG for name in multi)


@pytest.mark.parametrize(
    ("name", "sample", "drug", "predictor"),
    [
        ("ElasticNet", "scaledGeneExpression", "fingerprints", "elasticNet"),
        ("NaivePredictor", None, None, "naiveMean"),
        ("NaiveSampleMeanPredictor", "oneHot", "constant", ...),
        ("NaiveDrugMeanPredictor", "constant", "oneHot", ...),
        ("NaiveTissueMeanPredictor", "tissue", "constant", ...),
        ("NaiveTissueDrugMeanPredictor", "tissue", "oneHot", ...),
        ("NaiveMeanEffectsPredictor", "concatFeaturizers", "oneHot", ...),
        ("SingleDrugElasticNet", "scaledGeneExpression", None, "singleDrugElasticNet"),
        ("SingleDrugRandomForest", "scaledGeneExpression", None, "singleDrugRandomForest"),
        ("SingleDrugMorgoth", "scaledGeneExpression", None, "singleDrugMorgoth"),
        ("MOLIR", ..., None, ...),
        ("SuperFELTR", ..., None, ...),
    ],
)
def test_preset_featurizer_wiring(name: str, sample, drug, predictor) -> None:
    config = zoo.get(name)
    actual = (
        config.sample_featurizer and config.sample_featurizer.name,
        config.drug_featurizer and config.drug_featurizer.name,
        config.predictor.name,
    )

    for got, want in zip(actual, (sample, drug, predictor), strict=True):
        assert want is ... or got == want


def test_naive_mean_effects_concatenates_identity_and_a_tolerant_tissue() -> None:
    sample = zoo.get("NaiveMeanEffectsPredictor").sample_featurizer
    assert sample is not None
    children = sample.featurizers
    assert children is not None
    assert [child.name for child in children] == ["oneHot", "tissue"]
    assert children[1].options is not None
    assert children[1].options["allow_missing"] is True


@pytest.mark.parametrize("name", ["MultiViewRandomForest", "MultiViewXGBoost", "MultiViewLightGBM"])
def test_multi_view_zoo_presets_use_the_1_6_1_default_views(name: str) -> None:
    sample = zoo.get(name).sample_featurizer
    assert sample is not None
    assert sample.name == "concatFeaturizers"
    assert sample.featurizers is not None
    gene_expression, mutations = sample.featurizers
    assert (gene_expression.name, dict(gene_expression.options)) == (
        "scaledGeneExpression",
        {"gene_list": "landmark_genes"},
    )
    assert (mutations.name, mutations.view, dict(mutations.options)) == (
        "view",
        "mutations",
        {"gene_list": "drug_target_genes_all_drugs"},
    )


def test_get_rejects_an_unknown_name_with_unknown_name_error() -> None:
    with pytest.raises(UnknownNameError, match=r"Unknown zoo entry 'NoSuchPreset'\. Available: ") as caught:
        zoo.get("NoSuchPreset")
    assert isinstance(caught.value, KeyError)


def test_external_zoo_rejects_builtin_collision_and_is_atomic(tmp_path) -> None:
    entry = "  sample_featurizer: scaledGeneExpression\n  drug_featurizer: fingerprints\n  predictor: elasticNet\n"
    bad = tmp_path / "zoo.yaml"
    bad.write_text(f"goodEntry:\n{entry}ElasticNet:\n{entry}", encoding="utf-8")

    with pytest.raises(ValueError, match="collides with a built-in"):
        load_external_zoo_file(bad)

    assert "goodEntry" not in list_zoo_names(include_external=True)


def test_builtin_presets_are_marked_in_the_registry_metadata() -> None:
    registry = zoo_registry()

    assert set(registry.names()) == set(list_zoo_names(include_external=False))
    assert all(registry.metadata(name)["builtin"] for name in registry.names())


def test_an_external_entry_is_listed_and_a_second_load_of_the_same_file_changes_nothing(tmp_path) -> None:
    entry = "  sample_featurizer: scaledGeneExpression\n  drug_featurizer: fingerprints\n  predictor: elasticNet\n"
    path = tmp_path / "zoo.yaml"
    path.write_text(f"myElasticNet:\n{entry}", encoding="utf-8")

    assert load_external_zoo_file(path) == ["myElasticNet"]
    assert load_external_zoo_file(path) == ["myElasticNet"]

    assert "myElasticNet" in list_zoo_names()
    assert "myElasticNet" not in list_zoo_names(include_external=False)


def test_get_suggests_the_close_names_of_an_unknown_preset() -> None:
    with pytest.raises(UnknownNameError, match=r"Did you mean 'ElasticNet' or "):
        zoo.get("elasticnet")


def test_a_different_external_preset_of_a_taken_name_raises_unless_replace_is_given(tmp_path) -> None:
    path = tmp_path / "zoo.yaml"
    path.write_text("taken:\n  predictor: naiveMean\n", encoding="utf-8")
    load_external_zoo_file(path)
    path.write_text(
        "other:\n  predictor: naiveMean\n"
        "taken:\n  sample_featurizer: constant\n  drug_featurizer: oneHot\n  predictor: naiveDrugMean\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="zoo entry 'taken' already registered"):
        load_external_zoo_file(path)
    assert "other" not in list_zoo_names()
    assert zoo.get("taken").predictor.name == "naiveMean"

    assert load_external_zoo_file(path, replace=True) == ["other", "taken"]
    assert zoo.get("taken").predictor.name == "naiveDrugMean"


def test_replace_never_replaces_a_builtin_preset(tmp_path) -> None:
    path = tmp_path / "zoo.yaml"
    path.write_text("Ridge:\n  predictor: naiveMean\n", encoding="utf-8")

    with pytest.raises(ValueError, match="collides with a built-in"):
        load_external_zoo_file(path, replace=True)


def test_get_returns_the_frozen_entry() -> None:
    config = zoo.get("Ridge")

    assert config is zoo_registry().get("Ridge")
    with pytest.raises(ValidationError, match="frozen"):
        config.predictor = config.predictor  # type: ignore[misc]


def test_single_drug_knn_zoo_entry_standardizes_per_drug() -> None:
    config = zoo.get("SingleDrugKNN")

    assert config.predictor.name == "singleDrugKnn"
    assert config.sample_featurizer is not None
    assert (config.sample_featurizer.name, config.sample_featurizer.options) == (
        "landmarkGenes",
        {"gene_list": "landmark_genes"},
    )
    values = ModelSpec.from_name("SingleDrugKNN").hyperparameters
    assert values["sample_featurizer.landmarkGenes.standardize"] is False
    assert {key: value for key, value in values.items() if key.startswith("predictor.")} == {
        "predictor.singleDrugKnn.n_neighbors": 3,
        "predictor.singleDrugKnn.weights": "distance",
        "predictor.singleDrugKnn.mrmr_k": 20,
    }


def test_random_forest_ae_molgnet_zoo_entry_has_its_defaults() -> None:
    config = zoo.get("RandomForestAEMolGNet")

    assert config.predictor.name == "randomForest"
    assert config.sample_featurizer is not None
    assert config.sample_featurizer.name == "aeGeneExpression"
    assert config.sample_featurizer.options == {"gene_list": "tcga_autoencoder_genes_available"}
    assert config.drug_featurizer is not None
    assert config.drug_featurizer.name == "molgnetPooled"
    spec = ModelSpec.from_name("RandomForestAEMolGNet")
    assert spec.early_stopping is EarlyStopping.REQUIRED
    assert dict(spec.hyperparameters) == {
        "sample_featurizer.aeGeneExpression.epochs_autoencoder": 2000,
        "sample_featurizer.aeGeneExpression.lr_autoencoder": 1e-4,
        "sample_featurizer.aeGeneExpression.patience_autoencoder": 50,
        "sample_featurizer.aeGeneExpression.batch_size_autoencoder": 32,
        "sample_featurizer.aeGeneExpression.latent_dim_autoencoder": 512,
        "sample_featurizer.aeGeneExpression.hidden_dims_autoencoder": (2048, 1024),
        "drug_featurizer.molgnetPooled.pooling": "mean_max",
        "predictor.randomForest.n_estimators": 100,
        "predictor.randomForest.max_samples": 0.2,
        "predictor.randomForest.max_depth": 5,
    }
    assert spec.hyperparameter_space["predictor.randomForest.max_depth"]["choices"] == (5, 10, 30)


def test_multi_drug_sklearn_predictor_without_drug_featurizer_fails() -> None:
    preset = zoo.get("ElasticNet")
    with pytest.raises(ValidationError, match="requires a drug_featurizer"):
        ModelConfig(
            sample_featurizer=preset.sample_featurizer,
            drug_featurizer=None,
            predictor=preset.predictor,
            prediction_mode=preset.prediction_mode,
        )


@pytest.mark.parametrize("name", LITERATURE_ZOO_NAMES)
def test_literature_zoo_entries_validate_and_build_a_model(name: str) -> None:
    config = zoo.get(name)

    assert config.sample_featurizer is not None
    if name in BLOCK_ZOO_NAMES:
        assert config.drug_featurizer is not None
        assert predictor_registry.get(config.predictor.name).drug_inputs.kind == "blocks"
    assert DRPModel(ModelSpec(name, config)) is not None


def test_ensemble_mf_zoo_entry_matches_the_1_6_1_defaults() -> None:
    config = zoo.get("EnsembleMF")

    assert config.predictor.name == "ensembleMF"
    assert config.sample_featurizer is not None
    assert config.sample_featurizer.name == "scaledGeneExpression"
    assert config.sample_featurizer.options == {"gene_list": "landmark_genes", "transform": "rank"}
    assert config.drug_featurizer is not None
    assert config.drug_featurizer.hyperparameter_space is not None
    assert config.drug_featurizer.hyperparameter_space["n_bits"]["default"] == 256
    defaults = predictor_registry.get("ensembleMF").default_hyperparameters()
    assert (defaults["n_ensemble"], defaults["seed"]) == (20, 0)


def test_paccmann_zoo_entry_matches_the_1_6_1_defaults() -> None:
    config = zoo.get("PaccMann")

    assert config.sample_featurizer is not None
    assert config.sample_featurizer.name == "landmarkGenes"
    assert config.sample_featurizer.options == {
        "gene_list": "gene_list_paccmann_network_prop",
        "arcsinh": False,
        "fit_on_pairs": True,
    }
    assert config.drug_featurizer is not None
    assert config.drug_featurizer.name == "smilesTokens"
    defaults = predictor_registry.get("paccMann").default_hyperparameters()
    assert (defaults["epochs"], defaults["patience"]) == (10, 10)


def test_an_external_zoo_file_must_exist_and_hold_a_mapping(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="External zoo YAML not found"):
        load_external_zoo_file(tmp_path / "missing.yaml")
    listed = tmp_path / "list.yaml"
    listed.write_text("- ElasticNet\n", encoding="utf-8")
    with pytest.raises(TypeError, match="must contain a mapping"):
        load_external_zoo_file(listed)


def test_an_external_zoo_entry_must_be_a_mapping(tmp_path) -> None:
    path = tmp_path / "z.yaml"
    path.write_text("bad: not-a-dict\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_external_zoo_file(path)


def test_a_single_config_zoo_file_is_named_by_its_name_key(tmp_path) -> None:
    path = tmp_path / "z.yaml"
    path.write_text(
        "name: customEntry\npredictor: elasticNet\nsample_featurizer: scaledGeneExpression\n"
        "drug_featurizer: fingerprints\n",
        encoding="utf-8",
    )

    assert load_external_zoo_file(path) == ["customEntry"]
    assert zoo.get("customEntry").predictor.name == "elasticNet"


def test_an_invalid_external_entry_names_the_entry_and_the_file(tmp_path) -> None:
    path = tmp_path / "z.yaml"
    path.write_text("broken:\n  predictor: noSuchPredictor\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid zoo entry 'broken' in ") as caught:
        load_external_zoo_file(path)
    assert str(path) in str(caught.value)
