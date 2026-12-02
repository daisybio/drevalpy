"""Describe models: ``drevalpy.describe`` and the ``drevalpy describe`` command."""

from __future__ import annotations

from collections.abc import Sequence

from drevalpy.models.spec import ModelSpec, resolve_model

#: Row keys and table headers, in column order.
COLUMNS: dict[str, str] = {
    "model": "Model",
    "predictor": "Predictor",
    "sample_featurizer": "Sample featurizer",
    "drug_featurizer": "Drug featurizer",
    "accelerator": "Accelerator",
    "early_stopping": "Early stopping",
    "licenses": "Licenses",
}


def _describe_row(spec: ModelSpec) -> dict[str, str]:
    """Describe one model as one row keyed by the :data:`COLUMNS` keys.

    :param spec: The model to describe.
    :returns: The row, with ``""`` for a featurizer slot the model leaves empty.
    """
    from drevalpy.models.config._parse import format_featurizer_recipe

    config = spec.config
    sample, drug = config.sample_featurizer, config.drug_featurizer
    if spec.requires_early_stopping:
        early_stopping = "required"
    elif spec.supports_early_stopping:
        early_stopping = "optional"
    else:
        early_stopping = "none"
    return {
        "model": spec.name,
        "predictor": config.predictor.name,
        "sample_featurizer": "" if sample is None else format_featurizer_recipe(sample),
        "drug_featurizer": "" if drug is None else format_featurizer_recipe(drug),
        "accelerator": spec.accelerator.value,
        "early_stopping": early_stopping,
        "licenses": ", ".join(spec.licenses),
    }


def describe(models: Sequence[ModelSpec | str]) -> list[dict[str, str]]:
    """Describe models: their components, whether they use an accelerator, early stopping and licenses.

    A pipeline can route the models that use an accelerator to GPU nodes from the rows.

    :param models: Model recipes, or the zoo names or recipe strings of some.
    :returns: One row per model, in order, keyed by the :data:`COLUMNS` keys; ``""`` marks a featurizer slot the model
        leaves empty.
    """
    return [_describe_row(resolve_model(model)) for model in models]
