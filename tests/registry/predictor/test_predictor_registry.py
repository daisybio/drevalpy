"""Tests for predictor registration, lookup and the class invariants enforced at registration."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.abstract.matrix import MatrixPredictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.registry.predictor import predictor_registry
from drevalpy.registry.predictor import register as register_predictor
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator, ModelScope
from tests.registry._helpers import empty_component_registries


@pytest.fixture(autouse=True)
def _clear_registries() -> None:
    empty_component_registries()


class _ConcreteBlock(Predictor):
    sample_inputs = Inputs.blocks()
    drug_inputs = Inputs.blocks()

    def _fit(self, batch: PredictorInput) -> None:
        return None

    def _predict(self, batch: PredictorInput) -> np.ndarray:
        return np.zeros(len(batch), dtype=np.float64)


def _register(name: str, cls: type) -> type:
    return register_predictor(name, description=name)(cls)


@pytest.mark.parametrize(
    ("body", "missing"),
    [({}, "sample_inputs"), ({"sample_inputs": Inputs.matrix()}, "drug_inputs")],
    ids=["neither", "only-sample"],
)
def test_a_class_missing_an_inputs_declaration_is_rejected(body: dict, missing: str) -> None:
    with pytest.raises(TypeError, match=f"HalfInputsPred.{missing} must be an Inputs"):
        _register(
            "halfInputsPred",
            type("HalfInputsPred", (_ConcreteBlock,), {"sample_inputs": None, "drug_inputs": None, **body}),
        )

    assert "halfInputsPred" not in predictor_registry


@pytest.mark.parametrize("scope", [ModelScope.SINGLE_DRUG, ModelScope.MULTI_DRUG])
def test_a_predictor_of_either_scope_may_declare_an_accelerator(scope: ModelScope) -> None:
    cls = type("GpuPred", (_ConcreteBlock,), {"scope": scope})

    registered = register_predictor("gpuPred", description="x", accelerator=Accelerator.OPTIONAL)(cls)

    assert registered.accelerator is Accelerator.OPTIONAL


@pytest.mark.parametrize(
    ("base", "hooks"),
    [(Predictor, "_fit, _predict"), (MatrixPredictor, "_fit_matrix, _predict_matrix")],
    ids=["block", "matrix"],
)
def test_a_predictor_missing_its_hooks_is_rejected_naming_the_registry_and_the_name(base: type, hooks: str) -> None:
    body = {"sample_inputs": Inputs.blocks(), "drug_inputs": Inputs.blocks()}
    with pytest.raises(ValueError, match=rf"predictor 'abstractPred' \(AbstractPred\).*does not implement {hooks}"):
        _register("abstractPred", type("AbstractPred", (base,), body))

    assert "abstractPred" not in predictor_registry
