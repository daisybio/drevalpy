"""Tests for predictor input declarations."""

from __future__ import annotations

from typing import ClassVar

import pytest

from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import InputKind, Inputs, predictor_inputs
from drevalpy.registry.predictor import predictor_registry

_NONE = Inputs.none()
_MATRIX = Inputs.matrix()
_OMICS = Inputs.blocks("gene_expression", "mutations", "copy_number_variation_gistic")

#: ``(sample_inputs, drug_inputs)`` of every built-in predictor.
EXPECTED: dict[str, tuple[Inputs, Inputs]] = {
    "naiveMean": (_NONE, _NONE),
    "naiveDrugMean": (Inputs.blocks(), Inputs.blocks()),
    "naiveSampleMean": (Inputs.blocks(), Inputs.blocks()),
    "naiveMeanEffects": (Inputs.blocks("oneHot"), Inputs.blocks("oneHot")),
    "naiveTissueMean": (Inputs.blocks("tissue"), Inputs.blocks()),
    "naiveTissueDrugMean": (Inputs.blocks("tissue"), Inputs.blocks("oneHot")),
    **{
        name: (_MATRIX, _MATRIX)
        for name in (
            "elasticNet",
            "lasso",
            "ridge",
            "randomForest",
            "svr",
            "gradientBoosting",
            "adaboost",
            "knn",
            "lightgbm",
            "xgboost",
            "neuralNetwork",
        )
    },
    # Single-drug predictors route pairs by ``batch.drug_ids`` and read no drug features.
    "singleDrugElasticNet": (_MATRIX, _NONE),
    "singleDrugRandomForest": (_MATRIX, _NONE),
    "singleDrugKnn": (_MATRIX, _NONE),
    "singleDrugMorgoth": (_MATRIX, _NONE),
    "molir": (_OMICS, _NONE),
    "superfeltr": (_OMICS, _NONE),
    "dipk": (
        Inputs.blocks("gene_expression", "bionic_features"),
        Inputs.blocks("molgnet_features"),
    ),
    "drugGNN": (Inputs.blocks("gene_expression"), Inputs.blocks("drug_graph")),
    "ensembleMF": (Inputs.blocks("gene_expression"), Inputs.blocks("fingerprints")),
    "srmf": (Inputs.blocks("gene_expression"), Inputs.blocks("fingerprints")),
    "paccMann": (Inputs.blocks("gene_expression"), Inputs.blocks("smiles_tokens", "smiles_token_variants")),
    "pharmaFormer": (Inputs.blocks("gene_expression"), Inputs.blocks("bpe_smiles")),
    "precily": (Inputs.blocks("pathways"), Inputs.blocks("smilesvec")),
    "sparsego": (
        Inputs.blocks(("gene_expression", "mutations")),
        Inputs.blocks("fingerprints"),
    ),
}


def test_constructors() -> None:
    spec = "gene_expression"
    either = ("a", "b")

    assert Inputs.none() == Inputs(InputKind.NONE)
    assert Inputs.matrix() == Inputs(InputKind.MATRIX)
    assert Inputs.blocks(spec, either) == Inputs(InputKind.BLOCKS, (spec, either))
    assert Inputs.blocks().specs == ()


def test_the_expected_table_covers_every_builtin_predictor() -> None:
    builtins = {
        name for name in predictor_registry.names() if predictor_registry.get(name).__module__.startswith("drevalpy.")
    }
    assert builtins == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_builtin_predictor_declares_its_inputs(name: str) -> None:
    cls = predictor_registry.get(name)
    sample, drug = EXPECTED[name]

    assert isinstance(cls.sample_inputs, Inputs)
    assert isinstance(cls.drug_inputs, Inputs)
    assert (cls.sample_inputs, cls.drug_inputs) == (sample, drug)
    assert (predictor_inputs(cls, "sample"), predictor_inputs(cls, "drug")) == (sample, drug)


def test_an_undeclared_side_is_a_type_error() -> None:
    class Undeclared(Predictor):
        sample_inputs: ClassVar[Inputs] = Inputs.matrix()

        def _fit(self, batch) -> None:
            return None

        def _predict(self, batch):
            return None

    assert predictor_inputs(Undeclared, "sample") == Inputs.matrix()
    with pytest.raises(TypeError, match="Undeclared.drug_inputs must be an Inputs"):
        predictor_inputs(Undeclared, "drug")
