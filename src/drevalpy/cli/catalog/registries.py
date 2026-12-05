"""``drevalpy list`` commands over the registries and the zoo.

The five component registries are :class:`~drevalpy.registry._registry.Registry` instances,
so each command over them is a short wrapper around :func:`_show`, and so is the dataset
registry, which answers the same reads. Zoo presets have a table of their own, built from
:mod:`drevalpy.models.zoo` and rendered through the same helpers. Every lookup of a single
entry goes through the registry, so an unknown name fails with the registry's own message,
with its "Did you mean" suggestion.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Annotated, Any

import typer

if TYPE_CHECKING:
    from drevalpy.models.config import ModelConfig
    from drevalpy.registry._registry import Registry
    from drevalpy.registry.dataset._registry import DatasetRegistry
    from drevalpy.types.data.feature_source import Side

#: Optional entry name. Given, the command prints that entry's metadata instead
#: of the whole registry table.
EntryName = Annotated[
    str | None,
    typer.Argument(
        metavar="[NAME]",
        help="Show the metadata of a single entry instead of the whole table.",
    ),
]


def _show(
    registry: Registry[Any] | DatasetRegistry,
    title: str,
    name: str | None,
    details: Callable[[Any, str], Mapping[str, Any]] | None = None,
) -> None:
    """Render one registry, or the metadata of a single entry in it.

    :param registry: Registry to render.
    :param title: Plural heading for the table, e.g. ``"Predictors"``.
    :param name: Entry to describe, or ``None`` to render the whole table. An unregistered name fails with the
        registry's own unknown-name exception, whose message lists the registered names.
    :param details: Builds the facts shown for one entry from the registry and its name; defaults to the
        entry's registry metadata.
    """
    from ._render import render_frame, render_mapping

    if name is None:
        render_frame(
            registry.to_dataframe(),
            title=title,
            empty_hint=f"No {title.lower()} are registered.",
        )
        return
    facts = registry.metadata(name) if details is None else details(registry, name)
    render_mapping(dict(facts), title=name)


def list_predictors(name: EntryName = None) -> None:
    """List registered predictors."""
    from drevalpy.registry._component import predictor_component_metadata
    from drevalpy.registry.predictor import predictor_registry

    _show(predictor_registry, "Predictors", name, predictor_component_metadata)


def _show_featurizers(side: Side, name: str | None) -> None:
    """Render the featurizers of one side, or the metadata of one of them.

    :param side: Side whose featurizer registry to render.
    :param name: Featurizer to describe, or ``None`` for the whole table.
    """
    from drevalpy.registry._component import featurizer_component_metadata
    from drevalpy.registry.featurizer import featurizer_registry

    _show(featurizer_registry(side), f"{side.value.capitalize()} featurizers", name, featurizer_component_metadata)


def list_sample_featurizers(name: EntryName = None) -> None:
    """List registered featurizers usable on the sample side."""
    from drevalpy.types.data.feature_source import Side

    _show_featurizers(Side.SAMPLE, name)


def list_drug_featurizers(name: EntryName = None) -> None:
    """List registered featurizers usable on the drug side."""
    from drevalpy.types.data.feature_source import Side

    _show_featurizers(Side.DRUG, name)


def list_splitters(name: EntryName = None) -> None:
    """List registered split modes."""
    from drevalpy.registry.splitter import splitter_registry

    _show(splitter_registry, "Splitters", name)


def list_visualizations(name: EntryName = None) -> None:
    """List registered visualizations."""
    from drevalpy.registry.visualization import visualization_registry

    _show(visualization_registry, "Visualizations", name)


def _zoo_row(registry: Registry[ModelConfig], preset: str) -> list[Any]:
    """Return the table row of one zoo preset.

    :param registry: The zoo registry.
    :param preset: Registered preset name.
    :returns: Name, recipe, scope, prediction mode and origin.
    """
    config = registry.get(preset)
    origin = "built-in" if registry.metadata(preset).get("builtin") else "external"
    return [preset, config.recipe, config.scope.value, config.prediction_mode.value, origin]


def list_zoo_presets(name: EntryName = None) -> None:
    """List zoo presets, the named model configurations accepted by ``run``."""
    from drevalpy.models.config._parse import format_featurizer_recipe
    from drevalpy.models.zoo import list_zoo_names, zoo_registry

    from ._render import render_mapping, render_rows

    registry = zoo_registry()
    if name is None:
        render_rows(
            [_zoo_row(registry, preset) for preset in list_zoo_names()],
            columns=["Name", "Recipe", "Scope", "Prediction mode", "Origin"],
            title="Zoo presets",
            empty_hint="No zoo presets are registered.",
        )
        return
    config = registry.get(name)
    render_mapping(
        {
            "Recipe": config.recipe,
            "Scope": config.scope.value,
            "Prediction mode": config.prediction_mode.value,
            "Sample featurizer": format_featurizer_recipe(config.sample_featurizer)
            if config.sample_featurizer
            else None,
            "Drug featurizer": format_featurizer_recipe(config.drug_featurizer) if config.drug_featurizer else None,
            "Predictor": config.predictor.name,
        },
        title=name,
    )


def _dataset_details(registry: DatasetRegistry, name: str) -> dict[str, Any]:
    """Return the facts of one dataset: its metadata under capitalized keys and the URL of its source.

    :param registry: The dataset registry.
    :param name: Registered dataset name.
    :returns: ``Source``, ``File``, ``Origin`` and, when the source is registered, ``URL``.
    """
    metadata = registry.metadata(name)
    facts: dict[str, Any] = {key.capitalize(): value for key, value in metadata.items()}
    source = registry.sources.get(metadata["source"])
    if source is not None:
        facts["URL"] = source.url
    return facts


def list_datasets(name: EntryName = None) -> None:
    """List registered datasets, built-in and user-registered."""
    from drevalpy.registry.dataset import dataset_registry

    _show(dataset_registry, "Datasets", name, _dataset_details)
