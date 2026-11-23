"""Tests for the public curation steps: ``plan``, ``fit_chunk`` and ``collect`` give what ``curate`` gives."""

from __future__ import annotations

import anndata
import pytest
from upath import UPath

from drevalpy.curation import collect, curate, fit_chunk, plan
from drevalpy.errors import InvalidInputError
from tests.curation.conftest import build_dose_response_df

pytestmark = pytest.mark.slow


def test_the_steps_assemble_the_anndata_curate_returns(tmp_path: UPath) -> None:
    frame = build_dose_response_df()
    frame.to_csv(tmp_path / "wells.csv", index=False)

    plan(str(tmp_path / "wells.csv"), str(tmp_path / "plan"), fit_speed="fast", max_chunk_size=2)
    chunks = sorted((tmp_path / "plan" / "chunks").iterdir())
    assert len(chunks) > 1
    (tmp_path / "fitted").mkdir()
    for chunk in chunks:
        fit_chunk(str(chunk), str(tmp_path / "fitted" / f"{chunk.stem}.parquet"))
    collect(str(tmp_path / "plan"), str(tmp_path / "fitted"), str(tmp_path / "out.h5ad"))

    expected = curate(frame, fit_speed="fast", max_workers=1)
    result = anndata.read_h5ad(tmp_path / "out.h5ad")
    assert list(result.obs_names) == list(expected.obs_names)
    assert list(result.var_names) == list(expected.var_names)
    assert result.X.shape == expected.X.shape


def test_collect_names_the_chunks_without_a_fit(tmp_path: UPath) -> None:
    build_dose_response_df().to_csv(tmp_path / "wells.csv", index=False)
    plan(str(tmp_path / "wells.csv"), str(tmp_path / "plan"), fit_speed="fast")
    (tmp_path / "fitted").mkdir()

    with pytest.raises(InvalidInputError, match="no fit"):
        collect(str(tmp_path / "plan"), str(tmp_path / "fitted"), str(tmp_path / "out.h5ad"))


def test_an_unsupported_table_format_is_refused(tmp_path: UPath) -> None:
    (tmp_path / "wells.tsv").write_text("a\tb\n", encoding="utf-8")

    with pytest.raises(InvalidInputError, match="Unsupported file format: .tsv"):
        plan(str(tmp_path / "wells.tsv"), str(tmp_path / "plan"))
