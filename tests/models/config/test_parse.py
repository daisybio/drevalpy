"""The recipe grammar, and the rules every featurizer or predictor mapping follows."""

from __future__ import annotations

import re

import pytest

from drevalpy.models.config import FeaturizerConfig, PredictorConfig
from drevalpy.models.config._parse import (
    component_fields,
    expand_featurizer_recipe,
    fold_defaults,
    format_model_recipe,
    parse_model_recipe,
)
from drevalpy.registry.featurizer import get as get_featurizer


@pytest.mark.parametrize(
    "recipe", ["a+", "+a", "a++b", "a+[", "]+a", "view[a:b]", "[x]", "a[b][c]", "", "   ", "view[]"]
)
def test_featurizer_recipe_rejects_malformed_shapes(recipe: str) -> None:
    with pytest.raises(ValueError, match="Malformed featurizer recipe .*: atoms must be non-empty"):
        expand_featurizer_recipe(recipe)


@pytest.mark.parametrize(
    ("recipe", "expected"),
    [
        ("scaledGeneExpression", {"name": "scaledGeneExpression"}),
        ("view[expression]", {"name": "view", "view": "expression"}),
        (
            "view[expression]+pca[methylation]",
            {
                "name": "concatFeaturizers",
                "featurizers": [{"name": "view", "view": "expression"}, {"name": "pca", "view": "methylation"}],
            },
        ),
        (
            "  view[expression] + view[mutations]  ",
            {
                "name": "concatFeaturizers",
                "featurizers": [{"name": "view", "view": "expression"}, {"name": "view", "view": "mutations"}],
            },
        ),
        ("view[a+b]", {"name": "view", "view": "a+b"}),
        # Expansion transcribes without judging: unknown names and views pass through.
        ("scaledGeneExpression[gene_expression]", {"name": "scaledGeneExpression", "view": "gene_expression"}),
        ("notARegisteredName", {"name": "notARegisteredName"}),
    ],
    ids=["bare", "bracket", "two-bracket", "whitespace", "plus-inside-brackets", "bracket-on-non-view", "unknown-name"],
)
def test_recipe_expands_to_the_mapping_yaml_would_spell_out(recipe: str, expected: dict) -> None:
    assert expand_featurizer_recipe(recipe) == expected


def _slots(spec: str) -> tuple[str | None, str | None, str]:
    payload = parse_model_recipe(spec)
    sample, drug = payload["sample_featurizer"], payload["drug_featurizer"]
    return (
        sample["name"] if sample is not None else None,
        drug["name"] if drug is not None else None,
        payload["predictor"],
    )


def test_model_recipe_payload_carries_exactly_the_config_field_keys() -> None:
    assert parse_model_recipe("view[expression]+landmarkGenes:fingerprints:randomForest") == {
        "sample_featurizer": {
            "name": "concatFeaturizers",
            "featurizers": [{"name": "view", "view": "expression"}, {"name": "landmarkGenes"}],
        },
        "drug_featurizer": {"name": "fingerprints"},
        "predictor": "randomForest",
    }
    payload = parse_model_recipe("view[expression]:view[expression]:randomForest")
    assert payload["sample_featurizer"] == payload["drug_featurizer"] == {"name": "view", "view": "expression"}


def test_two_part_model_recipe_leaves_the_drug_slot_unset() -> None:
    assert parse_model_recipe("scaledGeneExpression:singleDrugElasticNet") == {
        "sample_featurizer": {"name": "scaledGeneExpression"},
        "drug_featurizer": None,
        "predictor": "singleDrugElasticNet",
    }


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("elasticNet", (None, None, "elasticNet")),
        ("scaledGeneExpression:fingerprints:elasticNet", ("scaledGeneExpression", "fingerprints", "elasticNet")),
        (
            "view[expression]+view[mutations]:fingerprints:randomForest",
            ("concatFeaturizers", "fingerprints", "randomForest"),
        ),
        (
            "  scaledGeneExpression : fingerprints : elasticNet  ",
            ("scaledGeneExpression", "fingerprints", "elasticNet"),
        ),
    ],
    ids=["predictor-only", "three-slot", "concat-slot", "whitespace"],
)
def test_model_recipe_slots_are_split(spec: str, expected: tuple[str | None, str | None, str]) -> None:
    assert _slots(spec) == expected


@pytest.mark.parametrize(
    "spec", ["a:b:c:d", " :b:c", ":x", "a::b", "a:", "view[a:b]:x:y", "view[a:b]:fingerprints:randomForest"]
)
def test_model_recipe_rejects_malformed_specs(spec: str) -> None:
    with pytest.raises(ValueError, match="Malformed model recipe"):
        parse_model_recipe(spec)


@pytest.mark.parametrize("spec", ["", "   "])
def test_model_recipe_rejects_blank_specs(spec: str) -> None:
    with pytest.raises(ValueError, match="must be a non-empty string"):
        parse_model_recipe(spec)


@pytest.mark.parametrize(
    ("slots", "expected"),
    [
        ((None, None, "naiveMean"), "naiveMean"),
        (("scaledGeneExpression", None, "singleDrugElasticNet"), "scaledGeneExpression:singleDrugElasticNet"),
        (("scaledGeneExpression", "fingerprints", "elasticNet"), "scaledGeneExpression:fingerprints:elasticNet"),
        (
            ("view[expression]+view[mutations]", "fingerprints", "randomForest"),
            "view[expression]+view[mutations]:fingerprints:randomForest",
        ),
    ],
    ids=["predictor-only", "two-slot", "three-slot", "concat-slot"],
)
def test_model_recipe_is_formatted_from_slots(slots: tuple[str | None, str | None, str], expected: str) -> None:
    assert format_model_recipe(*slots) == expected
    if "+" not in expected:
        assert _slots(expected) == slots


def test_formatting_rejects_a_drug_slot_without_a_sample_slot() -> None:
    with pytest.raises(ValueError, match="sample is required when drug is set"):
        format_model_recipe(None, "fingerprints", "elasticNet")


NO_NAME = "must be a recipe string or a mapping with a 'name' key; see docs/reference/recipes"


@pytest.mark.parametrize(
    "raw",
    [
        ["view[gene_expression]", "view[mutations]"],
        {"fingerprints": {"n_bits": 512}},
        {"pca[methylation]": None},
        {"view": "methylation", "options": {}},
        123,
    ],
    ids=["list", "one-key", "one-key-without-body", "no-name", "not-a-mapping"],
)
@pytest.mark.parametrize("model", [FeaturizerConfig, PredictorConfig])
def test_a_mapping_without_a_name_points_to_the_recipes_reference(raw: object, model: type) -> None:
    noun = "featurizer" if model is FeaturizerConfig else "predictor"
    with pytest.raises(ValueError, match=re.escape(f"A {noun} {NO_NAME}")):
        component_fields(raw, model, noun, "hint")


def test_unknown_keys_name_the_accepted_keys_and_the_hint() -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Extra inputs are not permitted: alpha. "
            "A predictor accepts the keys name, hyperparameter_space, defaults; hint"
        ),
    ):
        component_fields({"name": "elasticNet", "alpha": 1}, PredictorConfig, "predictor", "hint")


@pytest.mark.parametrize(
    ("defaults", "match"),
    [
        (
            {"not_a_knob": 1},
            "defaults of fingerprints: 'not_a_knob' is not a tunable hyperparameter "
            "(tunable: n_bits, radius, use_chirality, use_counts); put fixed constructor values under 'options'",
        ),
        (5, "defaults of fingerprints must be a mapping"),
    ],
    ids=["not-tunable", "not-a-mapping"],
)
def test_defaults_must_name_entries_of_the_space(defaults: object, match: str) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        fold_defaults(
            {"name": "fingerprints", "defaults": defaults}, get_featurizer("fingerprints", "drug"), "fingerprints"
        )


def test_defaults_move_the_default_of_the_declared_space_else_the_class_space() -> None:
    cls = get_featurizer("fingerprints", "drug")
    original = cls.get_hyperparameter_space()
    declared = {"n_bits": {"type": "pow2", "low": 8, "high": 11, "default": 256}}

    undeclared = {"defaults": {"n_bits": 512}}
    fold_defaults(undeclared, cls, "fingerprints")
    own = {"hyperparameter_space": declared, "defaults": {"n_bits": 512}}
    fold_defaults(own, cls, "fingerprints")

    assert undeclared == {"hyperparameter_space": {**original, "n_bits": {**original["n_bits"], "default": 512}}}
    assert own == {"hyperparameter_space": {"n_bits": {**declared["n_bits"], "default": 512}}}
    assert cls.get_hyperparameter_space() == original
