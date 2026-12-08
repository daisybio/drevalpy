"""Registration of predictor and featurizer classes, and the catalog facts listed for them.

The predictor and featurizer ``register`` decorators share :func:`component_decorator`: it
checks the description, tags, reference type and accelerator level when the decorator is created,
then rejects a class with unimplemented abstract members (a component that forgets ``_fit`` would
otherwise only fail when an experiment instantiates it), runs the kind's own checks and registers
the class. The description and tags live once, in the registry entry's metadata; the class gets its
``reference``, ``accelerator``, ``license`` and ``artifact_license``. The licenses and the
reference's fields are plain text shown in the catalog, stored as given.

``transductive`` is the one fact kept in both places: the entry's metadata, so ``drevalpy list`` shows
it as a column, and the class attribute, which decides at fit time whether the component receives the
unlabelled entities (``docs/explanation/transductive.rst``). The class attribute is the one runtime
code reads, since a fitted component is an instance whose registry entry may be gone.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any, TypeVar

from drevalpy.components.predictors.inputs import predictor_inputs
from drevalpy.registry._registry import Registry
from drevalpy.types.data.feature_source import Side
from drevalpy.types.enums import Accelerator

C = TypeVar("C", bound=type[Any])


@dataclass(frozen=True)
class LiteratureReference:
    """Repository, citation, and integration-deviation notes for a literature port.

    :param repo_url: URL of the original code.
    :param citation_text: The publication, as text.
    :param citation_doi: The publication's DOI, such as ``10.1234/example``.
    :param deviations: How the port differs from the original.
    """

    repo_url: str
    citation_text: str = ""
    citation_doi: str = ""
    deviations: str = ""


def _clean_tags(tags: Iterable[str] | None) -> frozenset[str]:
    """Return the non-blank *tags*, stripped.

    :param tags: Discovery tags given at registration, or ``None``.
    :returns: Stripped tags without blanks.
    :raises TypeError: If *tags* is a bare string or holds a non-string.
    """
    if isinstance(tags, str):
        msg = "tags must be an iterable of strings, not a bare string"
        raise TypeError(msg)
    cleaned: set[str] = set()
    for tag in tags or ():
        if not isinstance(tag, str):
            msg = f"tags must contain strings, got {type(tag).__name__}"
            raise TypeError(msg)
        if tag.strip():
            cleaned.add(tag.strip())
    return frozenset(cleaned)


@cache
def _package_license(top_level: str) -> str:
    """Return the ``License-Expression`` of the installed distribution of *top_level*, else ``NOASSERTION``."""
    for name in [*importlib.metadata.packages_distributions().get(top_level, []), top_level]:
        try:
            return importlib.metadata.distribution(name).metadata.get("License-Expression") or "NOASSERTION"
        except importlib.metadata.PackageNotFoundError:
            continue
    return "NOASSERTION"


def component_license(cls: type[Any]) -> str:
    """Return the license of a component's code: its declared ``license``, else its package's.

    The package is the installed distribution of the top-level module of ``cls.__module__``, and
    its license is its ``License-Expression`` metadata. A class from a file that is not part of an
    installed package (an extension file, a test module), or from a package without that field,
    has ``NOASSERTION``.

    :param cls: Component class.
    :returns: An SPDX license expression.
    """
    return getattr(cls, "license", None) or _package_license(cls.__module__.partition(".")[0])


def component_decorator(
    registry: Registry[type[Any]],
    name: str,
    *,
    description: str,
    tags: Iterable[str] | None,
    reference: LiteratureReference | None,
    accelerator: Accelerator | str,
    license: str | None,
    artifact_license: str | None,
    transductive: bool,
    replace: bool,
    validate: Callable[[str, type[Any]], None],
) -> Callable[[C], C]:
    """Return a class decorator that checks a component and registers it under *name*.

    A duplicate *name* makes :meth:`Registry.register` raise ``ValueError`` when the decorator runs,
    unless *replace* is true.

    :param registry: Registry of the component kind.
    :param name: Registry name of the component.
    :param description: Short human-readable summary, stored in the entry's metadata.
    :param tags: Optional discovery tags, stored in the entry's metadata.
    :param reference: Optional literature citation, set as the class's ``reference``.
    :param accelerator: Whether the component uses a torch accelerator, set as the
        class's ``accelerator``.
    :param license: SPDX license of the code the component was ported from, set as the class's
        ``license``; ``None`` means the license of the package that ships the component.
    :param artifact_license: SPDX license of the third-party files the component downloads, set
        as the class's ``artifact_license``; ``None`` when it downloads none.
    :param transductive: Whether the component reads the features of the entities it will be asked to
        predict when it is fitted, set as the class's ``transductive`` and stored in the entry's metadata.
    :param replace: Replace a component already registered under *name* instead of raising.
    :param validate: Invariants of the component kind, called as ``validate(name, cls)``.
    :returns: Decorator that registers and returns the decorated class.
    :raises ValueError: If *description* is blank, *accelerator* is not a level, or (when
        decorating) the class still has unimplemented abstract members.
    :raises TypeError: If *reference* is not a :class:`LiteratureReference` or *transductive* is not a
        ``bool``; bad *tags* raise ``TypeError`` too.
    """
    stripped = str(description).strip()
    if not stripped:
        msg = "description must be a non-empty string"
        raise ValueError(msg)
    if reference is not None and not isinstance(reference, LiteratureReference):
        msg = f"reference must be LiteratureReference, got {type(reference).__name__}"
        raise TypeError(msg)
    if not isinstance(transductive, bool):
        msg = f"transductive must be a bool, got {type(transductive).__name__}"
        raise TypeError(msg)
    level = Accelerator(accelerator)
    metadata = {"description": stripped, "tags": _clean_tags(tags), "transductive": transductive}

    def decorate(cls: C) -> C:
        missing = sorted(getattr(cls, "__abstractmethods__", frozenset()))
        if missing:
            msg = (
                f"{registry.kind} '{name}' ({cls.__name__}) does not implement {', '.join(missing)}. "
                "Implement the missing member(s), or register a concrete subclass instead of an abstract base."
            )
            raise ValueError(msg)
        validate(name, cls)
        registry.register(name, cls, metadata=metadata, replace=replace)
        cls.reference = reference
        cls.accelerator = level
        cls.license = license
        cls.artifact_license = artifact_license
        cls.transductive = transductive
        return cls

    return decorate


def _component_metadata(registry: Registry[type[Any]], name: str) -> dict[str, Any]:
    """Return the catalog facts every component shares.

    :param registry: Registry holding *name*; its metadata gives the description and tags and its ``kind``
        is reported as ``registry``.
    :param name: Name the class is registered under.
    :returns: Catalog metadata dict.
    """
    cls = registry.get(name)
    entry = registry.metadata(name)
    reference = getattr(cls, "reference", None)
    return {
        "registry": registry.kind,
        "name": name,
        "class_name": cls.__name__,
        "description": entry.get("description", ""),
        "tags": entry.get("tags", frozenset()),
        "repo_url": reference.repo_url if reference else "",
        "citation_doi": reference.citation_doi if reference else "",
        "citation_text": reference.citation_text if reference else "",
        "deviations": reference.deviations if reference else "",
        "accelerator": getattr(cls, "accelerator", Accelerator.NONE).value,
        "license": component_license(cls),
        "artifact_license": getattr(cls, "artifact_license", None) or "",
        "transductive": entry.get("transductive", False),
    }


def _output_format(cls: type[Any]) -> str:
    try:
        blocks = cls.output_blocks({})
    except Exception:  # noqa: BLE001 - a config-dependent featurizer has no default-config blocks
        return ""
    return ", ".join(dict.fromkeys(block_format.value for block_format in blocks.values()))


def featurizer_component_metadata(registry: Registry[type[Any]], name: str) -> dict[str, Any]:
    """Return the catalog facts of a registered featurizer: the shared ones, its side and output format.

    A featurizer that declares its blocks through ``output_blocks`` reports the formats of its
    default-config blocks, joined; one that emits none reports ``""``.

    :param registry: Featurizer registry of one side, holding *name*.
    :param name: Name the class is registered under.
    :returns: Catalog metadata dict.
    """
    cls = registry.get(name)
    meta = _component_metadata(registry, name)
    meta["side"] = cls.side
    meta["output_format"] = _output_format(cls)
    return meta


def predictor_component_metadata(registry: Registry[type[Any]], name: str) -> dict[str, Any]:
    """Return the catalog facts of a registered predictor: the shared ones and its input interface.

    The input interface is ``"block"`` when either side reads named blocks, else ``"matrix"``
    when either side reads a matrix, else ``"feature_free"``.

    :param registry: The predictor registry, holding *name*.
    :param name: Name the class is registered under.
    :returns: Catalog metadata dict.
    """
    cls = registry.get(name)
    meta = _component_metadata(registry, name)
    kinds = {predictor_inputs(cls, Side.SAMPLE).kind, predictor_inputs(cls, Side.DRUG).kind}
    meta["input_interface"] = "block" if "blocks" in kinds else "matrix" if "matrix" in kinds else "feature_free"
    return meta
