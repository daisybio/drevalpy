"""The model zoo: named model configurations, built in and external.

Every zoo preset lives in one :class:`~drevalpy.registry._registry.Registry` of ``ModelConfig``,
reached through :func:`zoo_registry`; :func:`get` looks one zoo preset up by name. The built-in
zoo presets are the ``*.yaml`` files in this directory, parsed on first access; each carries
``builtin=True`` in its registry metadata. External zoo presets come from :func:`load_external_zoo_file`.
Like every registry, the zoo raises on a name that is already taken unless the caller passes
``replace=True``; a built-in zoo preset is never replaced.

The registry is behind :func:`zoo_registry` rather than a module attribute, because a zoo preset is validated
against the predictor and featurizer registries, which must be filled before the first zoo preset is parsed.
"""

from __future__ import annotations

import logging
from typing import Any

from upath import UPath as Path

from drevalpy.models.config import ModelConfig
from drevalpy.models.config.model import from_dict, from_yaml, read_yaml_mapping
from drevalpy.registry._registry import Registry
from drevalpy.types.enums import ModelScope

_BUILTIN_ZOO_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
_ZOO: Registry[ModelConfig] = Registry("zoo preset")


def _load_builtin_entries() -> dict[str, ModelConfig]:
    """Parse every ``*.yaml`` preset shipped in this directory.

    A preset that fails validation is logged and skipped, so one broken file cannot hide
    the others.

    :returns: Mapping of preset name (the file stem) to its model config.
    """
    entries: dict[str, ModelConfig] = {}
    for path in sorted(_BUILTIN_ZOO_DIR.glob("*.yaml")):
        try:
            config = from_yaml(path)
        except ValueError as exc:
            # tests/models/test_model_roundtrip.py fails on a skipped preset; users only get the warning.
            logger.warning("Skipping built-in zoo preset %s, which fails validation: %s", path.name, exc)
            continue
        entries[path.stem] = config
    return entries


def zoo_registry() -> Registry[ModelConfig]:
    """Return the zoo registry, parsing the built-in presets on first access.

    The built-ins are parsed again whenever the registry is empty, which is also how a
    test's registry snapshot taken before the first access restores cleanly.

    :returns: The registry of every zoo preset, built-in ones first.
    """
    if not _ZOO:
        for name, config in _load_builtin_entries().items():
            _ZOO.register(name, config, metadata={"builtin": True})
    return _ZOO


def _builtin_names() -> frozenset[str]:
    registry = zoo_registry()
    return frozenset(name for name in registry.names() if registry.metadata(name).get("builtin"))


def list_zoo_names(
    *,
    include_external: bool = True,
    scope: ModelScope | str | None = None,
) -> list[str]:
    """Return sorted zoo preset names, optionally only the built-in ones or one scope.

    :param include_external: Include externally registered zoo presets.
    :param scope: Optional ``ModelScope`` (or its string value) filter for multi-drug vs single-drug presets.
    :returns: Sorted list of zoo preset names matching the filters.
    """
    registry = zoo_registry()
    builtin = _builtin_names()
    wanted = None if scope is None else ModelScope(scope)
    return sorted(
        name
        for name, config in registry.items()
        if (include_external or name in builtin) and (wanted is None or config.scope == wanted)
    )


def get(name: str) -> ModelConfig:
    """Return the zoo preset registered under *name*.

    An unknown *name* raises :class:`~drevalpy.errors.UnknownNameError`. Configs are deep-frozen,
    so the entry itself is returned and shared safely.

    :param name: Built-in or externally registered zoo preset name.
    :returns: The zoo ``ModelConfig``.
    """
    return zoo_registry().get(name)


def _parse_zoo_file(data: dict[str, Any], source: Path) -> list[tuple[str, ModelConfig]]:
    """Validate every preset of an external zoo file.

    A file holding one config (it has a ``predictor`` key) names its preset by its ``name``
    key, else by the file stem; any other file maps preset names to configs.

    :param data: Parsed YAML mapping.
    :param source: The file, for the messages and the default preset name.
    :returns: ``(name, config)`` per preset, in file order.
    :raises ValueError: If a preset is not a mapping, collides with a built-in preset or fails validation.
    """
    if "predictor" in data:
        payload = dict(data)
        entries = {str(payload.pop("name", source.stem)): payload}
    else:
        entries = {str(name): entry for name, entry in data.items()}
    parsed = []
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Zoo preset {name!r} must be a mapping in {source}")
        if name in _builtin_names():
            raise ValueError(f"External zoo preset {name!r} collides with a built-in preset")
        payload = {key: value for key, value in entry.items() if key != "name"}
        try:
            parsed.append((name, from_dict(payload, source=source)))
        except ValueError as exc:
            raise ValueError(f"Invalid zoo preset {name!r} in {source}: {exc}") from exc
    return parsed


def load_external_zoo_file(path: Path | str, *, replace: bool = False) -> list[str]:
    """Load one or more zoo presets from a YAML file.

    Validates the complete file before mutating the zoo. ``read_yaml_mapping`` raises
    ``FileNotFoundError`` for a missing file and ``TypeError`` for one that holds no mapping. Loading
    the same file again is harmless: a preset that equals the registered one is kept.

    :param path: YAML file mapping preset names to model configs, or holding one model config.
    :param replace: Replace a registered external preset of the same name that differs from the file's
        instead of raising; a built-in preset is never replaced.
    :returns: Names of presets loaded from the file.
    :raises ValueError: If a preset with a different config is already registered and *replace* is false.
    """
    yaml_path = Path(path)
    parsed = _parse_zoo_file(read_yaml_mapping(yaml_path, "External zoo YAML"), yaml_path)
    registry = zoo_registry()
    for name, config in parsed:
        if not replace and name in registry and registry.get(name) != config:
            raise ValueError(f"{registry.kind} {name!r} already registered")
    for name, config in parsed:
        registry.register(name, config, replace=True)
    return [name for name, _ in parsed]
