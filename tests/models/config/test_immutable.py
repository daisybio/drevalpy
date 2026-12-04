"""Deep-frozen config mappings and the freeze/thaw helpers."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from drevalpy.models import zoo
from drevalpy.models.config import FeaturizerConfig, PredictorConfig
from drevalpy.models.config.immutable import freeze_value, thaw_value


def test_a_shared_zoo_config_is_deeply_frozen() -> None:
    first = zoo.get("MultiViewLightGBM")
    assert first is zoo.get("MultiViewLightGBM")
    assert first.sample_featurizer is not None
    assert first.sample_featurizer.featurizers is not None
    child = first.sample_featurizer.featurizers[1]
    assert child.options is not None
    with pytest.raises(TypeError):
        child.options["gene_list"] = "landmark_genes"  # type: ignore[index]


def test_mapping_fields_are_deeply_frozen_views() -> None:
    featurizer = FeaturizerConfig.parse(
        {
            "name": "landmarkGenes",
            "options": {"gene_list": {"allow_missing": True, "nested": {"inner": [1, {"deep": 2}]}}},
        },
        "sample",
    )
    predictor = PredictorConfig.model_validate(
        {"name": "randomForest", "hyperparameter_space": {"n_estimators": {"default": 5, "options": [1, 2]}}}
    )

    assert featurizer.options is not None
    assert featurizer.hyperparameter_space is None
    assert predictor.hyperparameter_space is not None
    for mapping in (
        featurizer.options,
        featurizer.options["gene_list"],
        featurizer.options["gene_list"]["nested"],
        predictor.hyperparameter_space,
        predictor.hyperparameter_space["n_estimators"],
    ):
        assert isinstance(mapping, MappingProxyType)
        with pytest.raises(TypeError):
            mapping["injected"] = 1  # type: ignore[index]
    assert featurizer.options["gene_list"]["nested"]["inner"] == (1, MappingProxyType({"deep": 2}))
    assert predictor.hyperparameter_space["n_estimators"]["options"] == (1, 2)


def test_frozen_mappings_dump_plain_containers() -> None:
    featurizer = FeaturizerConfig.parse(
        {"name": "landmarkGenes", "options": {"gene_list": {"nested": {"inner": [1, {"deep": 2}]}}}}, "sample"
    )

    dumped = featurizer.model_dump(mode="python")

    assert dumped["options"] == {"gene_list": {"nested": {"inner": [1, {"deep": 2}]}}}
    assert isinstance(dumped["options"], dict)
    assert isinstance(dumped["options"]["gene_list"]["nested"]["inner"], list)
    assert isinstance(dumped["options"]["gene_list"]["nested"]["inner"][1], dict)
    assert featurizer.model_dump(mode="json")["options"] == dumped["options"]
    assert PredictorConfig(name="elasticNet").model_dump(mode="python")["hyperparameter_space"] is None


class TestFreezeAndThaw:
    def test_freeze_makes_mappings_sequences_and_sets_immutable_but_keeps_strings(self) -> None:
        frozen = freeze_value({"a": [1, {"b": {2, 3}}], "text": "abc", "raw": b"xy"})

        assert isinstance(frozen, MappingProxyType)
        assert frozen["a"][0] == 1 and isinstance(frozen["a"], tuple)
        assert frozen["a"][1]["b"] == frozenset({2, 3})
        assert (frozen["text"], frozen["raw"]) == ("abc", b"xy")

    def test_freezing_a_frozen_mapping_returns_it(self) -> None:
        frozen = freeze_value({"a": [1]})

        assert freeze_value(frozen) is frozen

    def test_thaw_returns_plain_containers_and_turns_sets_into_lists(self) -> None:
        thawed = thaw_value(freeze_value({"a": [1, {"b": {2}}], "text": "abc", "raw": b"xy"}))

        assert thawed == {"a": [1, {"b": [2]}], "text": "abc", "raw": b"xy"}
        assert type(thawed) is dict and type(thawed["a"]) is list

    def test_scalars_pass_through_both_ways(self) -> None:
        assert freeze_value(None) is None and thaw_value(1.5) == 1.5
