"""Register the built-in components by importing the modules that define them.

:data:`BUILTIN_MODULES` lists every module whose import registers a built-in predictor,
featurizer, splitter or visualization, in alphabetical order: the registries keep
registration order, so the order of every listing follows the module names. The list is
found, not written: a module under the component, splitter and plot packages is a built-in
module when it imports ``register`` from a ``drevalpy.registry`` package, so a new built-in
component needs no entry anywhere else. Its source is read rather than imported, because
importing every module would load the heavy libraries ``import drevalpy`` must not load.

:func:`register_builtins` imports them eagerly and is idempotent, since importing a module
twice registers nothing new. Registries are never re-populated after they are emptied:
tests that change a registry restore it from :meth:`Registry.snapshot
<drevalpy.registry._registry.Registry.snapshot>` instead.
"""

from __future__ import annotations

import importlib
import logging
import re
import traceback
from pathlib import Path
from typing import Any

from drevalpy.registry._registry import Registry

logger = logging.getLogger(__name__)

#: Packages that hold the built-in components, as paths below the ``drevalpy`` package.
_ROOTS = ("components/featurizers", "components/predictors", "data/splitters", "visualization/plots")

#: A module registers components when it imports the ``register`` decorator of a registry package; the import
#: may be parenthesised over several lines.
_REGISTERS = re.compile(
    r"^from drevalpy\.registry\.(?:predictor|featurizer|splitter|visualization)\S* import\s+(?:\([^)]*\)|[^\n]*)",
    re.MULTILINE,
)


def _discover_builtin_modules() -> tuple[str, ...]:
    """Find the modules under :data:`_ROOTS` whose source imports the ``register`` decorator of a registry.

    The source is read, not imported: importing every module of the component packages would load torch and the
    other libraries ``import drevalpy`` must not load.

    :returns: Dotted module names in alphabetical order.
    """
    package = Path(__file__).resolve().parents[1]
    modules = []
    for root in _ROOTS:
        for file in (package / root).rglob("*.py"):
            imports = _REGISTERS.finditer(file.read_text(encoding="utf-8"))
            if any(re.search(r"\bregister\b", match.group(0)) for match in imports):
                parts = file.relative_to(package.parent).with_suffix("").parts
                modules.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return tuple(sorted(modules))


#: Modules whose import registers the built-in components, in registration order.
BUILTIN_MODULES: tuple[str, ...] = _discover_builtin_modules()

_SKIPPED_MODULES: dict[str, str] = {}


def get_skipped_builtin_modules() -> dict[str, str]:
    """Return modules that could not be imported during built-in registration.

    :returns: Mapping of dotted module name to the formatted traceback of the
        import failure. Empty when every built-in module imported cleanly.
    """
    return dict(_SKIPPED_MODULES)


def _try_import(module_name: str) -> Exception | None:
    """Import *module_name*, returning the failure instead of raising it.

    :param module_name: Dotted name of a built-in component module.
    :returns: The import error, or ``None`` once the module is imported.
    """
    try:
        importlib.import_module(module_name)
    except (ImportError, AttributeError) as exc:
        return exc
    _SKIPPED_MODULES.pop(module_name, None)
    return None


def register_builtins() -> None:
    """Import every module in :data:`BUILTIN_MODULES`, so their decorators register the built-ins.

    A module that fails is recorded in :func:`get_skipped_builtin_modules` and reported
    at WARNING level, because a skipped module means its components silently disappear
    from the registries. Calling this again retries only the skipped modules.
    """
    for module_name in BUILTIN_MODULES:
        exc = _try_import(module_name)
        if exc is None:
            continue
        _SKIPPED_MODULES[module_name] = "".join(traceback.format_exception(exc))
        logger.warning(
            "Skipping built-in component module %s: its components will be unavailable (%s: %s)",
            module_name,
            type(exc).__name__,
            exc,
        )


def builtin_names(registry: Registry[Any]) -> tuple[str, ...]:
    """Return the names in *registry* whose entry is defined in a built-in module.

    :param registry: A component, splitter or visualization registry.
    :returns: Built-in names in registration order; plugin and extension entries are left out.
    """
    modules = frozenset(BUILTIN_MODULES)
    return tuple(name for name, obj in registry.items() if getattr(obj, "__module__", None) in modules)
