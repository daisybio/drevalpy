"""Describe models: ``drevalpy.describe`` and the ``drevalpy describe`` command."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from drevalpy.models.spec import ModelSpec, resolve_model

if TYPE_CHECKING:
    import pandas as pd

#: Column keys of the table and their headers, in column order.
COLUMNS: dict[str, str] = {
    "model": "Model",
    "predictor": "Predictor",
    "sample_featurizer": "Sample featurizer",
    "drug_featurizer": "Drug featurizer",
    "accelerator": "Accelerator",
    "early_stopping": "Early stopping",
    "transductive": "Transductive",
    "licenses": "Licenses",
}


def _describe_row(spec: ModelSpec) -> list[str | None]:
    """Describe one model as one row, in the order of :data:`COLUMNS`.

    :param spec: The model to describe.
    :returns: The row, with ``None`` for a featurizer slot the model leaves empty.
    """
    sample, drug = spec.config.featurizer_recipes
    return [
        spec.name,
        spec.config.predictor.name,
        sample,
        drug,
        spec.accelerator.value,
        spec.early_stopping.value,
        ", ".join(spec.transductive_components),
        ", ".join(spec.licenses),
    ]


def describe(models: Sequence[ModelSpec | str]) -> pd.DataFrame:
    """Describe models: their components, accelerator, early stopping, transductive components and licenses.

    A pipeline can route the models that use an accelerator to GPU nodes from the table.

    :param models: Model specs, or the zoo names or recipes of some.
    :returns: One row per model, in order, with the :data:`COLUMNS` keys as columns; ``None`` marks a featurizer
        slot the model leaves empty.
    """
    import pandas as pd

    return pd.DataFrame([_describe_row(resolve_model(model)) for model in models], columns=list(COLUMNS))
