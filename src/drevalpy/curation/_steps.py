"""``drevalpy.curation.plan``, ``fit_chunk`` and ``collect``: :func:`~drevalpy.curation.curate` as separate steps.

A workflow manager runs the three steps as jobs, so each reads and writes files and takes paths as ``str``.
:func:`plan` splits a curation into chunk files, :func:`fit_chunk` fits one chunk on one core, and :func:`collect`
assembles the fitted chunks into the AnnData that :func:`~drevalpy.curation.curate` returns. The file formats are in
:mod:`drevalpy.curation._plan`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from upath import UPath

from drevalpy.curation._fit import FitOptions
from drevalpy.curation._plan import (
    assemble,
    read_chunk,
    read_fitted,
    read_plan,
    write_fitted,
    write_plan,
)
from drevalpy.curation._plan import plan as plan_chunks
from drevalpy.curation._series import DEFAULT_MIN_DOSES
from drevalpy.errors import InvalidInputError

if TYPE_CHECKING:
    import pandas as pd


def read_table(path: str) -> pd.DataFrame:
    """Read a long-form dose-response table from CSV or Parquet.

    :param path: Path to a ``.csv``, ``.parquet`` or ``.pq`` file.
    :returns: The parsed frame.
    :raises InvalidInputError: If the suffix is not a supported format.
    """
    import pandas as pd

    file = UPath(path)
    suffix = file.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(file)
    raise InvalidInputError(f"Unsupported file format: {suffix}. Use .csv or .parquet.")


def plan(
    input_path: str,
    plan_dir: str,
    *,
    replicate_fits: bool = False,
    min_doses: int = DEFAULT_MIN_DOSES,
    metadata: Sequence[str] = (),
    normalize: bool = False,
    fit_speed: str = FitOptions.fit_speed,
    max_chunk_size: int = FitOptions.max_chunk_size,
) -> None:
    """Split a curation into chunks of curves, written as ``plan_dir/chunks/<name>.parquet``.

    The options are those of :func:`~drevalpy.curation.curate`; the plan records them, so :func:`fit_chunk` and
    :func:`collect` need none.

    :param input_path: CSV or Parquet file of the well-level table, as for :func:`~drevalpy.curation.curate`.
    :param plan_dir: Directory the plan and its ``chunks/`` are written to.
    :param replicate_fits: Whether to also fit every series on its own.
    :param min_doses: Minimum number of distinct doses for a series to be fitted.
    :param metadata: Further columns to keep per series in the replicate-fits table.
    :param normalize: Whether to apply median-centric normalization before fitting.
    :param fit_speed: Fitting thoroughness, one of :data:`~drevalpy.curation.FIT_SPEEDS`.
    :param max_chunk_size: Maximum number of curves in one chunk, the unit of parallel work.
    """
    work = plan_chunks(
        read_table(input_path),
        replicate_fits=replicate_fits,
        min_doses=min_doses,
        metadata=tuple(metadata),
        options=FitOptions(normalize=normalize, fit_speed=fit_speed, max_chunk_size=max_chunk_size),
    )
    write_plan(work, UPath(plan_dir))


def fit_chunk(chunk: str, output: str) -> None:
    """Fit the curves of one chunk of a plan, on one core.

    :param chunk: A chunk file written by :func:`plan`.
    :param output: Parquet file the fitted curves of the chunk are written to.
    """
    write_fitted(read_chunk(UPath(chunk)).run(), UPath(output))


def collect(plan_dir: str, fitted_dir: str, output: str) -> None:
    """Assemble the fitted chunks of a plan into the curve AnnData, as :func:`~drevalpy.curation.curate` returns it.

    :param plan_dir: Directory written by :func:`plan`.
    :param fitted_dir: Directory holding ``<chunk name>.parquet`` from :func:`fit_chunk` for every chunk.
    :param output: ``.h5ad`` file the AnnData is written to.
    :raises InvalidInputError: If a chunk of the plan has no fitted file in *fitted_dir*.
    """
    work = read_plan(UPath(plan_dir))
    fitted_root = UPath(fitted_dir)
    missing = [chunk.name for chunk in work.chunks if not (fitted_root / f"{chunk.name}.parquet").exists()]
    if missing:
        raise InvalidInputError(f"{len(missing)} chunk(s) have no fit in {fitted_dir}: {missing[:5]}")
    fitted = {chunk.name: read_fitted(fitted_root / f"{chunk.name}.parquet") for chunk in work.chunks}
    assemble(work, fitted).write_h5ad(UPath(output))
