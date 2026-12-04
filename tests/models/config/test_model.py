"""``ModelConfig``: its slots, recipe and scope, and the check of each side's featurizer against the predictor."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from drevalpy.components.predictors.inputs import Inputs
from drevalpy.models import zoo
from drevalpy.models.config import FeaturizerConfig, ModelConfig, PredictorConfig, from_recipe
from drevalpy.registry.predictor import predictor_registry
from drevalpy.types.data.feature_format import BlockSpec, FeatureFormat
from drevalpy.types.enums import ModelScope, PredictionMode
from tests.models.config._stubs import (
    register_block_predictor_stub,
    register_dense_trio,
    register_feature_free_predictor_stub,
    register_featurizer_stub,
    register_matrix_predictor_stub,
)
from tests.registry._helpers import empty_component_registries

SAMPLE = FeaturizerConfig(name="scaledGeneExpression", side="sample")


@pytest.mark.parametrize(
    ("drug", "predictor", "recipe"),
    [
        (FeaturizerConfig(name="oneHot", side="drug"), "randomForest", "scaledGeneExpression:oneHot:randomForest"),
        (None, "singleDrugElasticNet", "scaledGeneExpression:singleDrugElasticNet"),
    ],
    ids=["full-triple", "single-drug-without-drug-featurizer"],
)
def test_recipe(drug, predictor, recipe) -> None:
    config = ModelConfig(sample_featurizer=SAMPLE, drug_featurizer=drug, predictor=PredictorConfig(name=predictor))

    assert config.recipe == recipe
    assert config.drug_featurizer == drug


def test_recipe_of_a_predictor_only_baseline() -> None:
    config = ModelConfig(sample_featurizer=None, drug_featurizer=None, predictor=PredictorConfig(name="naiveMean"))

    assert config.recipe == "naiveMean"


@pytest.mark.parametrize(
    "recipe",
    [
        "view[gene_expression]+view[mutations]:fingerprints:randomForest",
        "pca[gene_expression]:fingerprints:elasticNet",
        "oneHot+tissue:oneHot:naiveMeanEffects",
    ],
)
def test_recipe_reads_back_into_the_same_components(recipe: str) -> None:
    config = from_recipe(recipe)

    assert config.recipe == recipe
    assert from_recipe(config.recipe) == config


def test_recipe_of_every_zoo_preset_reads_back_into_its_featurizer_trees() -> None:
    from drevalpy.models.zoo import list_zoo_names

    for name in list_zoo_names():
        config = zoo.get(name)
        recipe = from_recipe(config.recipe)
        for slot in ("sample_featurizer", "drug_featurizer"):
            original, read = getattr(config, slot), getattr(recipe, slot)
            assert (original and [leaf.selector for leaf in original.leaves()]) == (
                read and [leaf.selector for leaf in read.leaves()]
            ), name


def test_recipe_of_a_drug_only_stack_is_none() -> None:
    config = ModelConfig.model_construct(
        sample_featurizer=None,
        drug_featurizer=FeaturizerConfig(name="fingerprints", side="drug"),
        predictor=PredictorConfig(name="elasticNet"),
    )

    assert config.recipe is None


@pytest.mark.parametrize(
    ("drug", "predictor", "match"),
    [
        (None, "randomForest", "Predictor 'randomForest' requires a drug_featurizer"),
        (None, "elasticNet", "Predictor 'elasticNet' requires a drug_featurizer"),
    ],
    ids=["random-forest", "elastic-net"],
)
def test_inconsistent_featurizer_slots_are_rejected(drug, predictor, match) -> None:
    with pytest.raises(ValidationError, match=match):
        ModelConfig(sample_featurizer=SAMPLE, drug_featurizer=drug, predictor=PredictorConfig(name=predictor))


def test_scope_is_derived_from_the_predictor_and_never_stated() -> None:
    payload = {"sample_featurizer": "scaledGeneExpression", "predictor": "singleDrugElasticNet"}

    config = ModelConfig.model_validate(payload)

    assert config.scope is ModelScope.SINGLE_DRUG
    assert "scope" not in config.model_dump()
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ModelConfig.model_validate({**payload, "scope": "single_drug"})


@pytest.mark.parametrize(
    ("name", "expected"),
    [("elasticNet", ModelScope.MULTI_DRUG), ("singleDrugElasticNet", ModelScope.SINGLE_DRUG)],
)
def test_scope_reads_the_class_declaration(name: str, expected: ModelScope) -> None:
    drug = None if expected is ModelScope.SINGLE_DRUG else FeaturizerConfig(name="fingerprints", side="drug")
    config = ModelConfig(sample_featurizer=SAMPLE, drug_featurizer=drug, predictor=PredictorConfig(name=name))

    assert config.scope is expected


def test_model_config_parses_compact_sections() -> None:
    config = ModelConfig.model_validate(
        {
            "sample_featurizer": {
                "name": "concatFeaturizers",
                "featurizers": [
                    "scaledGeneExpression",
                    {"name": "pca", "view": "methylation", "defaults": {"n_components": 100}},
                    "view[mutations]",
                ],
            },
            "drug_featurizer": "fingerprints",
            "predictor": {"name": "randomForest", "defaults": {"n_estimators": 60}},
        }
    )

    assert isinstance(config.sample_featurizer, FeaturizerConfig)
    assert config.sample_featurizer.name == "concatFeaturizers"
    assert isinstance(config.drug_featurizer, FeaturizerConfig)
    assert config.drug_featurizer.name == "fingerprints"
    assert config.predictor.name == "randomForest"
    assert config.predictor.hyperparameter_space is not None
    assert config.predictor.hyperparameter_space["n_estimators"]["default"] == 60


def test_model_config_rejects_a_featurizer_in_a_slot_of_a_side_it_does_not_support() -> None:
    with pytest.raises(
        ValidationError, match="'fingerprints' is a drug featurizer and cannot be used on the sample side"
    ):
        ModelConfig.model_validate(
            {
                "sample_featurizer": "fingerprints",
                "drug_featurizer": FeaturizerConfig(name="fingerprints", side="drug"),
                "predictor": PredictorConfig(name="elasticNet"),
            }
        )


def test_config_is_serializable() -> None:
    config = ModelConfig(
        sample_featurizer=SAMPLE,
        drug_featurizer=FeaturizerConfig(name="fingerprints", side="drug"),
        predictor=PredictorConfig(
            name="elasticNet",
            hyperparameter_space={"alpha": {"type": "float", "low": 1e-4, "high": 10.0, "log": True, "default": 1.0}},
        ),
        prediction_mode=PredictionMode.REGRESSION,
    )
    payload = config.model_dump(mode="python")
    assert payload["sample_featurizer"]["name"] == "scaledGeneExpression"
    assert payload["predictor"]["hyperparameter_space"]["alpha"]["default"] == 1.0


def _template() -> ModelConfig:
    return ModelConfig(
        sample_featurizer=FeaturizerConfig(name="scaledGeneExpression", side="sample"),
        drug_featurizer=FeaturizerConfig(name="fingerprints", side="drug"),
        predictor=PredictorConfig(name="elasticNet"),
    )


def test_model_config_is_frozen_and_scope_is_read_only() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        _template().drug_featurizer = None
    assert isinstance(ModelConfig.scope, property)
    assert ModelConfig.scope.fset is None


def _model_config(**kwargs: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "predictor": PredictorConfig(name="randomForest"),
        "sample_featurizer": FeaturizerConfig(name="scaledGeneExpression", side="sample"),
        "drug_featurizer": FeaturizerConfig(name="fingerprints", side="drug"),
    }
    defaults.update(kwargs)
    return ModelConfig.model_validate(defaults)


def test_featurizers_holds_the_slots_that_are_set() -> None:
    config = _model_config()
    assert list(config.featurizers()) == ["sample", "drug"]
    assert config.featurizers()["sample"] is config.sample_featurizer
    assert list(
        _model_config(drug_featurizer=None, predictor=PredictorConfig(name="singleDrugElasticNet")).featurizers()
    ) == ["sample"]


def _dense_model_config(**overrides) -> ModelConfig:
    slots = {
        "sample_featurizer": FeaturizerConfig(name="denseSample", side="sample", view="gene_expression"),
        "drug_featurizer": FeaturizerConfig(name="denseDrug", side="drug", view="fingerprints"),
        "predictor": PredictorConfig(name="densePred"),
    }
    slots.update(overrides)
    return ModelConfig(**slots)


def _numeric(name: str) -> tuple[BlockSpec, ...]:
    return (BlockSpec(name, FeatureFormat.NUMERIC_MATRIX),)


class TestPredictorInputs:
    """Each side's featurizer against what the predictor reads, with stub components in empty registries."""

    @pytest.fixture(autouse=True)
    def _clear_registries(self) -> None:
        empty_component_registries()

    def test_valid_dense_config_passes(self) -> None:
        register_dense_trio()
        assert _dense_model_config() is not None

        config = ModelConfig.model_validate(
            {
                "sample_featurizer": {"name": "denseSample"},
                "drug_featurizer": {"name": "denseDrug"},
                "predictor": {"name": "densePred"},
            }
        )
        assert config.predictor.name == "densePred"

    def test_featurizer_in_a_slot_of_a_side_it_does_not_support_fails(self) -> None:
        register_dense_trio()
        with pytest.raises(
            (ValueError, ValidationError),
            match="'denseDrug' is a drug featurizer and cannot be used on the sample side",
        ):
            _dense_model_config(sample_featurizer=FeaturizerConfig(name="denseDrug", side="sample"))

    def test_unknown_sample_featurizer_fails(self) -> None:
        register_dense_trio()
        with pytest.raises((ValueError, ValidationError), match="Unknown sample featurizer 'missing'"):
            _dense_model_config(sample_featurizer=FeaturizerConfig(name="missing", side="sample"))

    def test_graph_featurizer_with_matrix_predictor_fails(self) -> None:
        register_featurizer_stub("graphSample", side="sample", output_format=FeatureFormat.GRAPH)
        register_featurizer_stub("denseDrug", side="drug")
        register_matrix_predictor_stub("densePred")

        with pytest.raises((ValueError, ValidationError), match="Sample featurizer output_format|numeric_matrix"):
            _dense_model_config(sample_featurizer=FeaturizerConfig(name="graphSample", side="sample"))

    def test_graph_format_match_passes_for_block_predictor(self) -> None:
        register_featurizer_stub("graphSample", side="sample", output_format=FeatureFormat.GRAPH)
        register_featurizer_stub("graphDrug", side="drug", output_format=FeatureFormat.GRAPH)
        register_block_predictor_stub("graphPred")

        assert (
            ModelConfig(
                sample_featurizer=FeaturizerConfig(name="graphSample", side="sample"),
                drug_featurizer=FeaturizerConfig(name="graphDrug", side="drug"),
                predictor=PredictorConfig(name="graphPred"),
            )
        ) is not None

    def test_block_schema_reports_missing_named_block(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("wrong_name"))
        register_featurizer_stub("drugBlocks", side="drug", output_block_specs=_numeric("fingerprints"))
        register_block_predictor_stub(
            "blockPred",
            sample_blocks=_numeric("gene_expression"),
            drug_blocks=_numeric("fingerprints"),
        )

        with pytest.raises(
            (ValueError, ValidationError),
            match=r"blockPred.*needs sample block\(s\) \['gene_expression'\].*emits \[wrong_name\]",
        ):
            ModelConfig(
                sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample"),
                drug_featurizer=FeaturizerConfig(name="drugBlocks", side="drug"),
                predictor=PredictorConfig(name="blockPred"),
            )

    def test_matrix_inputs_accept_any_numeric_blocks(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("wrong_name"))
        register_featurizer_stub("denseDrug", side="drug")
        register_matrix_predictor_stub("densePred")

        assert _dense_model_config(sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample")) is not None

    def test_block_inputs_accept_a_featurizer_emitting_them(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("gene_expression"))
        register_featurizer_stub("denseDrug", side="drug")
        register_block_predictor_stub("blockPred").sample_inputs = Inputs.blocks(*_numeric("gene_expression"))

        assert (
            _dense_model_config(
                sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample"),
                predictor=PredictorConfig(name="blockPred"),
            )
        ) is not None

    def test_block_inputs_name_the_missing_block_and_what_is_emitted(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("wrong_name"))
        register_featurizer_stub("denseDrug", side="drug")
        register_block_predictor_stub("blockPred").sample_inputs = Inputs.blocks(
            *_numeric("gene_expression"), *_numeric("tissue")
        )

        with pytest.raises(
            (ValueError, ValidationError),
            match=r"needs sample block\(s\) \['gene_expression', 'tissue'\].*emits \[wrong_name\]",
        ):
            ModelConfig(
                sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample"),
                drug_featurizer=FeaturizerConfig(name="denseDrug", side="drug"),
                predictor=PredictorConfig(name="blockPred"),
            )

    def test_block_alternatives_need_one_of_them(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("tissue"))
        register_featurizer_stub("denseDrug", side="drug")
        alternatives = (*_numeric("gene_expression"), *_numeric("tissue"))
        register_block_predictor_stub("blockPred").sample_inputs = Inputs.blocks(alternatives)

        assert (
            _dense_model_config(
                sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample"),
                predictor=PredictorConfig(name="blockPred"),
            )
        ) is not None

    def test_block_alternatives_fail_when_none_of_them_is_emitted(self) -> None:
        register_featurizer_stub("cellBlocks", side="sample", output_block_specs=_numeric("methylation"))
        register_featurizer_stub("denseDrug", side="drug")
        alternatives = (*_numeric("gene_expression"), *_numeric("tissue"))
        register_block_predictor_stub("blockPred").sample_inputs = Inputs.blocks(alternatives)

        with pytest.raises(
            (ValueError, ValidationError),
            match=r"blockPred.*needs one of the sample blocks \[gene_expression, tissue\].*emits \[methylation\]",
        ):
            _dense_model_config(
                sample_featurizer=FeaturizerConfig(name="cellBlocks", side="sample"),
                predictor=PredictorConfig(name="blockPred"),
            )

    @pytest.mark.parametrize(
        ("supported", "accepted"),
        [
            (frozenset({PredictionMode.REGRESSION}), False),
            (frozenset({PredictionMode.REGRESSION, PredictionMode.CLASSIFICATION}), True),
        ],
        ids=["regression-only", "both-modes"],
    )
    def test_the_prediction_mode_must_be_one_the_predictor_supports(self, supported, accepted) -> None:
        register_dense_trio()
        predictor_registry.get("densePred").supported_modes = supported
        mode = PredictionMode.CLASSIFICATION

        if accepted:
            assert _dense_model_config(prediction_mode=mode).prediction_mode is mode
        else:
            with pytest.raises(
                (ValueError, ValidationError),
                match=r"Predictor .densePred. does not support prediction_mode=.*CLASSIFICATION.*supported_modes=.*REG",
            ):
                _dense_model_config(prediction_mode=mode)

    def test_a_single_drug_predictor_may_read_drug_features_but_need_not_be_given_a_featurizer_for_them(self) -> None:
        register_featurizer_stub("denseSample", side="sample", output_format=FeatureFormat.NUMERIC_MATRIX)
        stub = register_matrix_predictor_stub("perDrug")
        stub.scope = ModelScope.SINGLE_DRUG
        sample_only = {"sample_featurizer": FeaturizerConfig(name="denseSample", side="sample", view="gene_expression")}

        assert ModelConfig(drug_featurizer=None, predictor=PredictorConfig(name="perDrug"), **sample_only) is not None

        stub.scope = ModelScope.MULTI_DRUG
        with pytest.raises((ValueError, ValidationError), match="Predictor 'perDrug' requires a drug_featurizer"):
            ModelConfig(drug_featurizer=None, predictor=PredictorConfig(name="perDrug"), **sample_only)

    def test_none_inputs_forbid_a_featurizer(self) -> None:
        register_featurizer_stub("denseSample", side="sample")
        register_feature_free_predictor_stub("naiveMean")

        with pytest.raises((ValueError, ValidationError), match="reads no sample features"):
            ModelConfig(
                sample_featurizer=FeaturizerConfig(name="denseSample", side="sample", view="gene_expression"),
                drug_featurizer=None,
                predictor=PredictorConfig(name="naiveMean"),
            )

    def test_feature_free_predictor_without_featurizers_passes(self) -> None:
        register_feature_free_predictor_stub("naiveMean")

        assert (
            ModelConfig(sample_featurizer=None, drug_featurizer=None, predictor=PredictorConfig(name="naiveMean"))
            is not None
        )

    def test_feature_using_predictors_need_featurizers(self) -> None:
        register_dense_trio()
        with pytest.raises((ValueError, ValidationError), match="requires a sample_featurizer"):
            _dense_model_config(sample_featurizer=None, drug_featurizer=None)


def test_baseline_tag_does_not_allow_missing_featurizers() -> None:
    with pytest.raises((ValueError, ValidationError), match="requires a sample_featurizer"):
        ModelConfig(sample_featurizer=None, drug_featurizer=None, predictor=PredictorConfig(name="naiveMeanEffects"))


def test_single_drug_scope_needs_no_drug_featurizer() -> None:
    assert (
        ModelConfig(
            sample_featurizer=FeaturizerConfig(name="scaledGeneExpression", side="sample"),
            drug_featurizer=None,
            predictor=PredictorConfig(name="singleDrugElasticNet"),
        )
    ) is not None


def test_feature_based_predictor_requires_a_drug_featurizer() -> None:
    with pytest.raises(ValidationError, match="requires a drug_featurizer"):
        _model_config(predictor=PredictorConfig(name="naiveSampleMean"), drug_featurizer=None)
