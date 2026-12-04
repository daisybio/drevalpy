"""Tests for predictor input declarations."""

from __future__ import annotations

from typing import ClassVar

import pytest

from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs, predictor_inputs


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
