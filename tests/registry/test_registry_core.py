"""Tests for the discovered built-in registration and the registries built on ``Registry``."""

from __future__ import annotations

import re

import pytest

from drevalpy.models.config.featurizer import requires_explicit_view
from drevalpy.registry._all import all_registries, restore_all, snapshot_all
from drevalpy.registry._builtins import (
    _REGISTERS,
    BUILTIN_MODULES,
    builtin_names,
    get_skipped_builtin_modules,
    register_builtins,
)
from drevalpy.registry._component import featurizer_component_metadata
from drevalpy.registry.featurizer import featurizer_registries
from drevalpy.registry.predictor import predictor_registry
from drevalpy.registry.splitter import splitter_registry
from drevalpy.types.data.feature_format import FeatureFormat
from tests._trusted_subprocess import run_trusted_python


def test_every_builtin_module_imports() -> None:
    assert get_skipped_builtin_modules() == {}


def test_register_builtins_is_idempotent() -> None:
    before = {kind: registry.names() for kind, registry in all_registries().items()}

    register_builtins()

    assert {kind: registry.names() for kind, registry in all_registries().items()} == before


def test_builtin_modules_are_found_in_alphabetical_order() -> None:
    assert list(BUILTIN_MODULES) == sorted(BUILTIN_MODULES)
    assert "drevalpy.components.predictors.naive.mean" in BUILTIN_MODULES
    assert "drevalpy.data.splitters.builtins" in BUILTIN_MODULES
    assert "drevalpy.visualization.plots.violin" in BUILTIN_MODULES
    # Helpers, algorithms and base classes import no registry decorator, so they are not imported at startup.
    assert "drevalpy.components.predictors.druggnn.algorithm" not in BUILTIN_MODULES
    assert "drevalpy.components.predictors.abstract.base" not in BUILTIN_MODULES


def test_every_discovered_builtin_module_registers_something() -> None:
    defined_in = {
        getattr(obj, "__module__", None) for registry in all_registries().values() for _, obj in registry.items()
    }

    assert set(BUILTIN_MODULES) <= defined_in


@pytest.mark.parametrize(
    ("line", "registers"),
    [
        ("from drevalpy.registry.predictor import register", True),
        ("from drevalpy.registry.featurizer import Featurizer, register", True),
        ("from drevalpy.registry.visualization import (\n    Plot,\n    register,\n)", True),
        ("from drevalpy.registry.predictor import predictor_registry", False),
        ("from drevalpy.registry._registry import Registry", False),
        ("    from drevalpy.registry.predictor import register", False),
    ],
)
def test_a_module_registers_when_it_imports_the_register_decorator_of_a_registry(line: str, registers: bool) -> None:
    found = any(re.search(r"\bregister\b", match.group(0)) for match in _REGISTERS.finditer(line))

    assert found is registers


def test_builtin_names_follow_registration_order() -> None:
    assert builtin_names(splitter_registry) == ("LDO", "LSO", "LPO", "LStO", "LTO")
    for registry in [*featurizer_registries.values(), predictor_registry]:
        assert builtin_names(registry) == tuple(name for name in registry.names() if name in builtin_names(registry))


def test_builtin_names_leave_out_other_registrations() -> None:
    class NotBuiltin:
        pass

    predictor_registry.register("notBuiltin", NotBuiltin)

    assert "notBuiltin" in predictor_registry
    assert "notBuiltin" not in builtin_names(predictor_registry)


def test_restore_all_undoes_registrations_in_every_registry() -> None:
    snapshots = snapshot_all()
    predictor_registry.register("transient", object)
    splitter_registry.register("TRANSIENT", object)

    restore_all(snapshots)

    assert "transient" not in predictor_registry
    assert "TRANSIENT" not in splitter_registry


def test_builtin_featurizers_report_their_side_and_default_blocks() -> None:
    for side, registry in featurizer_registries.items():
        for name, cls in registry.items():
            meta = featurizer_component_metadata(registry, name)
            assert meta["side"] == cls.side == side, name
            if not requires_explicit_view(cls):
                assert all(isinstance(fmt, FeatureFormat) for fmt in cls.output_blocks({}).values()), name


@pytest.mark.slow
def test_fresh_process_registers_all_builtins() -> None:
    script = """
from drevalpy.registry.featurizer import featurizer_registries
from drevalpy.registry.predictor import predictor_registry
assert len(featurizer_registries["sample"].names()) == 17
assert len(featurizer_registries["drug"].names()) == 12
assert len(predictor_registry) == 31
print("ok")
"""
    completed = run_trusted_python(script)

    assert completed.returncode == 0, completed.stderr
    assert "ok" in completed.stdout
