"""Load external featurizers, predictors, splitters, visualizations, and zoo entries.

Example::

    from drevalpy.registry._extensions import load_extensions

    load_extensions(
        directories=["./my_components"],
        zoo_files=["./my_zoo.yaml"],
    )

When ``directories`` is omitted, ``load_extensions`` falls back to the
``DREVALPY_EXTENSIONS_DIR`` environment variable: one directory, or several joined
with :data:`os.pathsep` (``:`` on POSIX, ``;`` on Windows). Passing ``directories``
explicitly, even as an empty list, ignores the variable.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from upath import UPath as Path

from drevalpy.errors import InputNotFoundError, InvalidInputError
from drevalpy.registry._all import all_registries, restore_all, snapshot_all

#: Environment variable naming extension directories, joined with :data:`os.pathsep`.
EXTENSIONS_DIR_ENV_VAR = "DREVALPY_EXTENSIONS_DIR"

#: Module name -> registry names the file added when it was loaded, so a repeat load can be skipped.
_LOADED_FILES: dict[str, dict[str, frozenset[str]]] = {}


def _extension_module_name(file_path: Path) -> str:
    digest = hashlib.sha256(str(file_path).encode()).hexdigest()[:16]
    return f"drevalpy_user_extension_{file_path.stem}_{digest}"


def _names() -> dict[str, frozenset[str]]:
    """Return the names currently in every in-memory registry.

    :returns: Registered names per registry kind.
    """
    return {kind: frozenset(registry.names()) for kind, registry in all_registries().items()}


def _added_since(before: dict[str, frozenset[str]]) -> dict[str, frozenset[str]]:
    now = _names()
    return {kind: now[kind] - before[kind] for kind in now}


def _is_still_registered(added: dict[str, frozenset[str]]) -> bool:
    now = _names()
    return all(names <= now[kind] for kind, names in added.items())


@contextmanager
def _rollback_on_error(failure: str | None = None, *, module_name: str | None = None) -> Iterator[None]:
    """Restore every registry, and drop *module_name* from ``sys.modules``, if the body raises.

    :param failure: When given, an exception that is not an ``ImportError`` is re-raised as an
        ``ImportError`` with this message, chained to the original; otherwise it propagates as it is.
    :param module_name: Module to remove from ``sys.modules`` on failure.
    :yields: Nothing; the body is the load.
    :raises ImportError: If the body raised and *failure* is given and the exception was not an ``ImportError``.
    """  # noqa: DOC503
    snapshot = snapshot_all()
    try:
        yield
    except Exception as exc:
        if module_name is not None:
            sys.modules.pop(module_name, None)
        restore_all(snapshot)
        if failure is None or isinstance(exc, ImportError):
            raise
        raise ImportError(failure) from exc


def load_extension_module(module_name: str) -> None:
    """Import a Python module so its registration decorators run.

    An import that fails, or a registration that fails mid-load, raises ``ImportError`` and leaves
    the registries as they were.

    :param module_name: Dotted import path of an installed or ``PYTHONPATH`` module.
    :raises InvalidInputError: If *module_name* is empty.
    """
    if not module_name:
        msg = "module_name must be a non-empty string"
        raise InvalidInputError(msg)
    with _rollback_on_error(f"Failed to import extension module '{module_name}'"):
        importlib.import_module(module_name)


def load_extension_file(path: Path | str) -> None:
    """Import one Python file so its registration decorators run.

    Loading the same file twice is harmless: while everything the first load registered is
    still registered, the second call does nothing.

    :param path: Path to a ``.py`` file containing ``@register_*`` decorators.
    :raises InputNotFoundError: If *path* does not exist.
    :raises ImportError: If the file cannot be executed or registration fails mid-load.
    """
    file_path = Path(path).resolve()
    if not file_path.is_file():
        msg = f"Extension file not found: {file_path}"
        raise InputNotFoundError(msg)
    module_name = _extension_module_name(file_path)
    previous = _LOADED_FILES.get(module_name)
    if previous is not None and module_name in sys.modules and _is_still_registered(previous):
        return
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        msg = f"Could not load extension file: {file_path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    before = _names()
    with _rollback_on_error(f"Failed to import extension file '{file_path}'", module_name=module_name):
        spec.loader.exec_module(module)
        _LOADED_FILES[module_name] = _added_since(before)


def _load_yaml_extension(path: Path) -> None:
    """Inspect YAML top-level keys: dataset config vs zoo entry."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return

    if "sources" in data or "datasets" in data:
        from drevalpy.registry.dataset import dataset_registry
        from drevalpy.registry.dataset._models import DrevalConfig

        # Read as DrevalConfig.from_raw reads the config file: a source is a plain URL or a mapping.
        config = DrevalConfig.from_raw({kind: data.get(kind) or {} for kind in ("sources", "datasets")})
        for name, source in config.sources.items():
            dataset_registry.register_source(name, source.url, source.storage_options)
        for name, dataset in config.datasets.items():
            dataset_registry.register(name, dataset.source, dataset.file)
    else:
        from drevalpy.models.zoo import load_external_zoo_file

        load_external_zoo_file(path)


def load_extension_dir(path: Path | str) -> None:
    """Import all ``*.py`` files and load all ``*.yaml`` files from a directory.

    Python files are imported in sorted order (skipping ``__init__.py``).
    YAML files are inspected and dispatched to either the dataset registry
    or the zoo loader. Loading the same directory twice is harmless. If any file fails to
    load, all registries are restored to their state before the call and the error propagates.

    :param path: Directory containing extension modules (non-recursive).
    :raises InputNotFoundError: If *path* is not a directory.
    """  # noqa: DOC503
    dir_path = Path(path).resolve()
    if not dir_path.is_dir():
        msg = f"Extension directory not found: {dir_path}"
        raise InputNotFoundError(msg)

    with _rollback_on_error():
        for file_path in sorted(dir_path.glob("*.py")):
            if file_path.name != "__init__.py":
                load_extension_file(file_path)
        for yaml_file in sorted(dir_path.glob("*.yaml")):
            _load_yaml_extension(yaml_file)


def extension_dirs_from_env() -> list[str]:
    """Return the directories named by ``DREVALPY_EXTENSIONS_DIR``.

    The value is split on :data:`os.pathsep`; empty entries are dropped.

    :returns: Directories in the order written, or an empty list when the variable is unset or empty.
    """
    raw = os.environ.get(EXTENSIONS_DIR_ENV_VAR, "")
    return [entry for entry in raw.split(os.pathsep) if entry]


def load_extensions(
    *,
    modules: list[str] | None = None,
    files: list[Path | str] | None = None,
    directories: list[Path | str] | None = None,
    zoo_files: list[Path | str] | None = None,
) -> None:
    """Load extension modules/files/directories and optional external zoo YAML.

    :param modules: Installed module names to import.
    :param files: Individual ``.py`` extension files.
    :param directories: Directories scanned for ``*.py`` and ``*.yaml`` extension files. ``None`` means
        the directories listed in ``DREVALPY_EXTENSIONS_DIR`` (split on :data:`os.pathsep`), if set; any
        explicit list, including ``[]``, means the variable is not read.
    :param zoo_files: External zoo YAML files resolved into ``ModelSpec`` recipes.
    """
    for module_name in modules or []:
        load_extension_module(module_name)
    for file_path in files or []:
        load_extension_file(file_path)
    dirs = extension_dirs_from_env() if directories is None else directories
    for directory in dirs:
        load_extension_dir(directory)
    if zoo_files:
        from drevalpy.models.zoo import load_external_zoo_file

        for zoo_path in zoo_files:
            load_external_zoo_file(zoo_path)
