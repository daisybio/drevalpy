"""Tests for the public curation steps: ``plan``, ``fit_chunk`` and ``collect`` give what ``curate`` gives."""

from __future__ import annotations

import numpy as np
import pytest
from upath import UPath

from drevalpy.curation import Chunk, Plan, collect, curate, fit_chunk, plan
from tests.curation._helpers import build_dose_response_df

pytestmark = pytest.mark.slow


def test_the_steps_assemble_the_anndata_curate_returns(tmp_path: UPath) -> None:
    table = build_dose_response_df()

    plan(table, fit_speed="fast", max_chunk_size=2).save(tmp_path / "plan")
    chunks = [Chunk.load(path) for path in sorted((tmp_path / "plan" / "chunks").iterdir())]
    assert len(chunks) > 1
    result = collect(Plan.load(tmp_path / "plan"), {chunk.name: fit_chunk(chunk) for chunk in chunks})

    expected = curate(table, fit_speed="fast", max_workers=1)
    assert list(result.obs_names) == list(expected.obs_names)
    assert list(result.var_names) == list(expected.var_names)
    np.testing.assert_array_equal(result.X, expected.X)
    assert result.layers.keys() == expected.layers.keys()
    for name in expected.layers.keys():
        np.testing.assert_array_equal(result.layers[name], expected.layers[name], err_msg=name)
