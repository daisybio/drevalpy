"""The splitter registry: registration, validation wrapping and aliases.

Tests register into the module registry; ``tests/conftest.py`` restores it after each test.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from drevalpy.data.quality import CurveQuality
from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.registry.splitter import Validation, get, splitter_registry
from drevalpy.registry.splitter import register as register_splitter
from drevalpy.registry.splitter._validation import SplitValidationError
from drevalpy.types.data.fold import Fold
from drevalpy.types.data.selection_mask import SelectionMask
from tests._fake_dataset import FakeResponseDataset

_SHAPE = (4, 3)
QUALITY = CurveQuality.default()


def _mask(rows: tuple[int, ...]) -> SelectionMask:
    array = np.zeros(_SHAPE, dtype=bool)
    array[list(rows), :] = True
    return SelectionMask(array)


def _fold(test_rows: tuple[int, ...] = (2, 3)) -> Fold:
    return Fold(train=_mask((0, 1)), test=_mask(test_rows), val=SelectionMask(np.zeros(_SHAPE, dtype=bool)))


@pytest.fixture
def dataset() -> FakeResponseDataset:
    return FakeResponseDataset(shape=_SHAPE, density=1.0)


@pytest.fixture
def register() -> Callable[..., Any]:
    def _register(mode: str = "MY_LSO", description: str = "one clean fold", **kwargs: Any):
        def splitter(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
            return [_fold()]

        return register_splitter(mode, description=description, validation="LSO", **kwargs)(splitter)

    return _register


def test_an_unknown_mode_raises() -> None:
    with pytest.raises(UnknownNameError, match=r"Unknown split mode 'nope'\. Available: LDO"):
        get("nope")
    with pytest.raises(UnknownNameError, match="Unknown split mode 'nope'"):
        splitter_registry.metadata("nope")


def test_register_wraps_keeps_registration_order_and_resolves(register: Callable) -> None:
    wrapped = register(mode="ZZZ")
    register(mode="AAA")

    assert wrapped.__name__ == "splitter"
    assert splitter_registry.names()[-2:] == ("ZZZ", "AAA")
    assert get("ZZZ") is wrapped
    assert dict(splitter_registry.metadata("ZZZ")) == {
        "description": "one clean fold",
        "validation": "LSO",
    }


def test_re_registering_is_rejected_unless_replaced(register: Callable) -> None:
    register(description="first")
    with pytest.raises(ValueError, match="'MY_LSO' already registered"):
        register(description="second")
    assert splitter_registry.metadata("MY_LSO")["description"] == "first"

    second = register(description="second", replace=True)
    assert splitter_registry.metadata("MY_LSO")["description"] == "second"
    assert get("MY_LSO") is second


def test_an_unknown_validation_is_rejected_at_registration() -> None:
    with pytest.raises(InvalidInputError, match="validation='NOPE'; expected one of LSO, LDO, LPO, LTO, LStO"):
        register_splitter("MY_MODE", description="bad", validation="NOPE")


def test_quality_parameter_is_required_unless_kwargs() -> None:
    def old_style(dataset, n_splits=5, validation_ratio=0.1, random_state=42):
        return [_fold()]

    with pytest.raises(InvalidInputError, match="must accept a keyword parameter 'quality"):
        register_splitter("OLD_STYLE", description="no quality", validation="LSO")(old_style)
    assert "OLD_STYLE" not in splitter_registry

    register_splitter("KWARGS", description="takes **kwargs", validation="LSO")(lambda *args, **kwargs: [_fold()])
    assert "KWARGS" in splitter_registry


def test_the_wrapper_runs_validation(dataset: FakeResponseDataset) -> None:
    leaky = register_splitter("LEAKY", description="leaks a sample", validation="LSO")(
        lambda dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality: [_fold((1, 2))]
    )

    assert splitter_registry.metadata("LEAKY")["validation"] == "LSO"
    with pytest.raises(SplitValidationError, match="LSO validation failed"):
        leaky(dataset, quality=QUALITY)


def test_the_wrapper_passes_quality_and_manages_metadata(dataset: FakeResponseDataset) -> None:
    seen: list[CurveQuality] = []

    def records(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
        seen.append(quality)
        fold = _fold()
        if n_splits == 9:
            fold.metadata["split_mode"] = "custom"
        return [fold]

    wrapped = register_splitter("RECORDS", description="records the rule", validation="LSO")(records)
    folds = wrapped(dataset, n_splits=3, validation_ratio=0.2, random_state=7, quality=CurveQuality.off())

    assert seen == [CurveQuality.off()]
    assert folds[0].metadata == {
        "split_mode": "RECORDS",
        "fold_index": 0,
        "n_splits": 3,
        "validation_ratio": 0.2,
        "random_state": 7,
    }
    assert wrapped(dataset, n_splits=9, quality=QUALITY)[0].metadata["split_mode"] == "custom"


def test_the_listing_has_a_validation_column(register: Callable) -> None:
    register()

    frame = splitter_registry.to_dataframe()
    assert list(frame.columns) == ["Name", "Description", "Validation"]
    assert frame.iloc[-1].tolist() == ["MY_LSO", "one clean fold", "LSO"]


def test_the_builtin_modes_are_registered_and_the_old_lco_name_is_not() -> None:
    assert {"LSO", "LDO", "LPO", "LTO", "LStO"} <= set(splitter_registry.names())
    assert "LCO" not in splitter_registry
    with pytest.raises(UnknownNameError, match="Unknown split mode 'LCO'"):
        get("LCO")


def test_a_validation_member_registers_like_its_value() -> None:
    register_splitter("MEMBER", description="by member", validation=Validation.LDO)(lambda *args, **kwargs: [_fold()])

    assert splitter_registry.metadata("MEMBER")["validation"] is Validation.LDO
