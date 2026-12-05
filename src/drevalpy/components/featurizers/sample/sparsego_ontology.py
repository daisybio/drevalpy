"""SparseGO ontology-aligned sample featurizer."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Self, TypedDict

import numpy as np

from drevalpy.components.featurizers._dense import view_matrix
from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
from drevalpy.errors import NotFittedError
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.views import SPARSEGO_KEY


class InputType(StrEnum):
    """The omics input of SparseGO: which view the ontology genes are read from."""

    EXPRESSION = "expression"
    MUTATIONS = "mutations"

    @property
    def view(self) -> str:
        """The omics view backing this input type."""
        return "mutations" if self is InputType.MUTATIONS else "gene_expression"


class SparseGOOntologyMetadata(TypedDict):
    """Fitted state of the SparseGO featurizer: the resolved ontology.

    The blocks it emits annotate ``layer_connections`` and ``gene2id_mapping_ont``, and name their features by
    ``ontology_gene_order``.
    """

    layer_connections: list[np.ndarray]
    gene2id_mapping_ont: dict[str, int]
    ontology_gene_order: tuple[str, ...]


@register("sparsegoOntology", side=Side.SAMPLE, description="SparseGO ontology-aligned expression or mutation inputs.")
class SparseGOOntologyFeaturizer(Featurizer):
    """Align an active omics view with the SparseGO ontology gene ordering."""

    @classmethod
    def _config_view(cls, config: Mapping[str, Any]) -> str:
        """Return the view selected by the ``input_type`` of *config*, else by the space default.

        :param config: Construction kwargs of the featurizer.
        :returns: ``mutations`` or ``gene_expression``.
        """
        input_type = config.get("input_type", cls.get_hyperparameter_space()["input_type"]["default"])
        return InputType(input_type).view

    @classmethod
    def output_blocks(cls, config: Mapping[str, Any]) -> dict[str, FeatureFormat]:
        """Name the active SparseGO block from ``input_type``.

        :param config: Construction kwargs of the featurizer.
        :returns: Single metadata-bearing numeric block for the active omics view.
        """
        return {cls._config_view(config): FeatureFormat.NUMERIC_MATRIX}

    @classmethod
    def views(cls, config: Mapping[str, Any]) -> tuple[str, ...]:
        """Return the omics view selected by ``input_type``.

        :param config: Construction kwargs of the featurizer.
        :returns: Single-element tuple with the active omics view.
        """
        return (cls._config_view(config),)

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return tunable SparseGO input type.

        :returns: Hyperparameter search space mapping.
        """
        return {
            "input_type": {
                "type": "categorical",
                "choices": [item.value for item in InputType],
                "default": InputType.EXPRESSION.value,
            }
        }

    def __init__(self, *, input_type: InputType | str = InputType.EXPRESSION) -> None:
        """Select the omics view to align with the ontology.

        :param input_type: An :class:`InputType`; any other value raises ``ValueError``.
        """
        self._view = InputType(input_type).view
        self._metadata: SparseGOOntologyMetadata | None = None

    def fit(self, source: FeatureSource, entities: FitEntities) -> Self:
        """Copy the ontology metadata of the source into fitted state.

        :param source: Feature source holding the SparseGO ontology metadata, as ``uns["sparsego"]`` does.
        :param entities: The usable entity IDs to fit on.
        :returns: This featurizer, fitted.
        :raises ValueError: If the source has no usable ontology metadata.
        """
        raw: Any = source.uns(SPARSEGO_KEY)
        if not (isinstance(raw, dict) and ("layer_connections" in raw or "ontology_file" in raw or "ontology" in raw)):
            raise ValueError("SparseGO ontology metadata is missing; load features through sparsegoOntology")
        from drevalpy.components.predictors.literature.sparsego.utils import resolve_ontology_metadata

        connections, mapping, order = resolve_ontology_metadata(raw)
        self._metadata = {
            "layer_connections": connections,
            "gene2id_mapping_ont": mapping,
            "ontology_gene_order": tuple(order),
        }
        return self

    def transform(self, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
        """Return the active view's rows for *ids* in ontology gene order, with the ontology attached.

        A view that lacks ontology genes raises ``FeatureMismatchError``.

        :param source: Feature source of the sample side.
        :param ids: Sample IDs, in output order.
        :returns: Result with one metadata-rich numeric block.
        :raises NotFittedError: If called before ``fit``.
        :raises ValueError: If the view has no feature names.
        """
        metadata = self._metadata
        if metadata is None:
            raise NotFittedError("SparseGOOntologyFeaturizer must be fit before transform")
        if source.feature_names(self._view) is None:
            raise ValueError("SparseGO requires named input features to align ontology genes")
        matrix = view_matrix(source, self._view, ids, metadata["ontology_gene_order"])
        block = FeatureBlock(
            matrix.astype(np.float32),
            feature_names=metadata["ontology_gene_order"],
            annotations={
                "layer_connections": metadata["layer_connections"],
                "gene2id_mapping_ont": metadata["gene2id_mapping_ont"],
            },
        )
        return FeaturizerOutput(ids, {self._view: block})
