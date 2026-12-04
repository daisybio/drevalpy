"""Shared helpers for naive predictor unit tests."""

from __future__ import annotations

import numpy as np

from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.data.response_table import ResponseTable


def one_hot(labels: list[str] | np.ndarray, categories: list[str]) -> np.ndarray:
    """Build a dense float64 one-hot matrix for *labels* over *categories*."""
    index = {category: i for i, category in enumerate(categories)}
    matrix = np.zeros((len(labels), len(categories)), dtype=np.float64)
    for row, label in enumerate(labels):
        col = index.get(str(label))
        if col is not None:
            matrix[row, col] = 1.0
    return matrix


def _as_feature_blocks(blocks: dict[str, np.ndarray | FeatureBlock] | None) -> dict[str, FeatureBlock]:
    if not blocks:
        return {}
    wrapped: dict[str, FeatureBlock] = {}
    for name, value in blocks.items():
        if isinstance(value, FeatureBlock):
            wrapped[name] = value
        else:
            wrapped[name] = FeatureBlock(np.asarray(value, dtype=np.float32))
    return wrapped


def naive_batch(
    *,
    n_pairs: int | None = None,
    response: np.ndarray | None = None,
    sample_features: np.ndarray | None = None,
    drug_features: np.ndarray | None = None,
    sample_blocks: dict[str, np.ndarray | FeatureBlock] | None = None,
    drug_blocks: dict[str, np.ndarray | FeatureBlock] | None = None,
    sample_pair_idx: np.ndarray | None = None,
    drug_pair_idx: np.ndarray | None = None,
) -> PredictorInput:
    """Build a matrix-native batch whose pair IDs are derived from the indexed entity rows.

    The pair count is *n_pairs*, else the length of the first of *response*, *sample_pair_idx* and
    *drug_pair_idx* that is given.
    """
    if n_pairs is None:
        counted = next(array for array in (response, sample_pair_idx, drug_pair_idx) if array is not None)
        n_pairs = len(counted)
    if sample_features is None:
        sample_features = np.ones((n_pairs, 1), dtype=np.float64)
    if drug_features is None:
        drug_features = np.ones((n_pairs, 1), dtype=np.float64)
    if sample_pair_idx is None:
        sample_pair_idx = np.arange(n_pairs, dtype=np.int64)
    if drug_pair_idx is None:
        drug_pair_idx = np.arange(n_pairs, dtype=np.int64)
    cell_entities = np.array([f"entity_cl_{i}" for i in range(len(sample_features))], dtype=str)
    drug_entities = np.array([f"entity_d_{i}" for i in range(len(drug_features))], dtype=str)
    sample_ids = cell_entities[np.asarray(sample_pair_idx, dtype=np.int64)]
    drug_ids = drug_entities[np.asarray(drug_pair_idx, dtype=np.int64)]

    cell_blocks = _as_feature_blocks(sample_blocks)
    drug_blocks = _as_feature_blocks(drug_blocks)
    if not cell_blocks:
        cell_blocks = {"matrix": FeatureBlock(np.asarray(sample_features, dtype=np.float64))}
    if not drug_blocks:
        drug_blocks = {"matrix": FeatureBlock(np.asarray(drug_features, dtype=np.float64))}
    return PredictorInput(
        ResponseTable(
            response=np.full(len(sample_ids), np.nan) if response is None else np.asarray(response, dtype=np.float64),
            sample_ids=sample_ids,
            drug_ids=drug_ids,
        ),
        sample=FeaturizerOutput(cell_entities, cell_blocks),
        drug=FeaturizerOutput(drug_entities, drug_blocks),
    )
