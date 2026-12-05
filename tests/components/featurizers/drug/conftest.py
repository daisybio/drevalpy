"""Shared fixtures for the drug featurizer tests."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import FeatureSource, Side
from tests._feature_source import MockFeatureSource


@pytest.fixture
def drug_source(synthetic_dataset: Dataset) -> FeatureSource:
    return FeatureSource(synthetic_dataset, "drug")


@pytest.fixture
def smiles_only(synthetic_dataset: Dataset) -> MockFeatureSource:
    """The synthetic drugs' SMILES without any stored view."""
    smiles = synthetic_dataset.response.var["canonical_smiles"]
    return MockFeatureSource(
        {}, side=Side.DRUG, smiles={str(drug): smiles[drug] for drug in synthetic_dataset.drug_ids}
    )


@pytest.fixture
def drug_ids(synthetic_dataset: Dataset) -> np.ndarray:
    """Every drug of the synthetic dataset, in dataset order."""
    return np.asarray(synthetic_dataset.drug_ids)
