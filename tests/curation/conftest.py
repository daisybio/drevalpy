"""Shared concentration-response fixtures for the curation tests."""

from __future__ import annotations

import anndata
import numpy as np
import pandas as pd
import pytest

from drevalpy.curation import curate
from tests.curation._helpers import build_concentration_response_df


@pytest.fixture()
def concentration_response_df() -> pd.DataFrame:
    """Artificial concentration-response data: 3 samples x 2 drugs."""
    return build_concentration_response_df()


@pytest.fixture(scope="session")
def curated_adata() -> anndata.AnnData:
    """``curate`` run once on :func:`build_concentration_response_df`; treat as immutable."""
    return curate(build_concentration_response_df(), max_workers=1, fit_speed="fast")


@pytest.fixture()
def concentration_response_df_with_replicates(concentration_response_df: pd.DataFrame) -> pd.DataFrame:
    """Same data duplicated with replicate column."""
    rng = np.random.default_rng(99)
    rep1 = concentration_response_df.copy()
    rep1["replicate"] = 1
    rep2 = concentration_response_df.copy()
    rep2["replicate"] = 2
    rep2["intensity"] = rep2["intensity"] + rng.normal(0, 0.01, size=len(rep2))
    return pd.concat([rep1, rep2], ignore_index=True)
