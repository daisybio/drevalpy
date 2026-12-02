"""A curation split into steps that can run in one process or as separate jobs.

:func:`plan` numbers the series of a well table and splits the pooled fit (and, with replicate
fits, the per-series fit) into the :class:`~drevalpy.curation._fit.Chunk` of a :class:`Plan`;
:func:`~drevalpy.curation._fit.fit_chunk` fits one chunk; :func:`collect` turns the fitted chunks
into the curve AnnData. :func:`drevalpy.curation.curate` runs the three steps in one process. A
workflow manager runs them as separate jobs through ``drevalpy curation plan``, ``fit-chunk`` and
``collect`` (:mod:`drevalpy.cli.curation`), with the files :meth:`Plan.save`, :meth:`Chunk.save
<drevalpy.curation._fit.Chunk.save>` and :func:`write_fitted` produce in between.

A chunk file carries everything its fit needs (its curves, its group's description and the fit
options) and nothing else, so equal chunks are equal files: a workflow manager that caches tasks
by input content refits only the chunks whose curves or options changed. Each value is stored
once: ``plan.json`` holds only the chunk names and whether the replicate fits are on, and the
options and group descriptions of the plan are those of its chunks.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
from upath import UPath

from drevalpy.curation._fit import (
    FORMAT_VERSION,
    STATUS_COLUMN,
    Chunk,
    FitOptions,
    FitSpeed,
    Source,
    Status,
    check_format,
    combine_fits,
    fit_chunk,
    split,
)
from drevalpy.curation._series import DEFAULT_MIN_DOSES
from drevalpy.errors import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import anndata

logger = logging.getLogger(__name__)

_PLAN_FILE = "plan.json"
_SERIES_FILE = "series.parquet"
_CHUNK_DIR = "chunks"


@dataclass(frozen=True)
class Plan:
    """The work of one curation, before any curve is fitted.

    :param replicate_fits: Whether every series is also fitted on its own.
    :param series: The series table of :func:`drevalpy.curation._series.number_series`.
    :param chunks: Every chunk of both fits; each carries its fit options and group description.
    """

    replicate_fits: bool
    series: pd.DataFrame
    chunks: list[Chunk]

    def save(self, directory: str | UPath) -> None:
        """Write the plan to *directory*: ``plan.json``, ``series.parquet`` and ``chunks/<name>.parquet``.

        :param directory: The directory, created if missing.
        """
        directory = UPath(directory)
        (directory / _CHUNK_DIR).mkdir(parents=True, exist_ok=True)
        description = {
            "format": FORMAT_VERSION,
            "replicate_fits": self.replicate_fits,
            "chunks": [chunk.name for chunk in self.chunks],
        }
        (directory / _PLAN_FILE).write_text(json.dumps(description, indent=2, sort_keys=True), encoding="utf-8")
        with (directory / _SERIES_FILE).open("wb") as handle:
            self.series.to_parquet(handle, index=False)
        for chunk in self.chunks:
            chunk.save(directory / _CHUNK_DIR / f"{chunk.name}.parquet")

    @classmethod
    def load(cls, directory: str | UPath) -> Plan:
        """Read a plan written by :meth:`save`.

        :param directory: The plan directory.
        :returns: The plan.
        """
        directory = UPath(directory)
        description = json.loads((directory / _PLAN_FILE).read_text(encoding="utf-8"))
        check_format(description, directory / _PLAN_FILE)
        with (directory / _SERIES_FILE).open("rb") as handle:
            series = pd.read_parquet(handle)
        return cls(
            replicate_fits=bool(description["replicate_fits"]),
            series=series,
            chunks=[Chunk.load(directory / _CHUNK_DIR / f"{name}.parquet") for name in description["chunks"]],
        )


def plan(
    table: pd.DataFrame,
    *,
    replicate_fits: bool = False,
    min_doses: int = DEFAULT_MIN_DOSES,
    metadata: Sequence[str] = (),
    normalize: bool = False,
    fit_speed: FitSpeed = FitOptions.fit_speed,
    max_chunk_size: int = FitOptions.max_chunk_size,
) -> Plan:
    """Split the curation of a well table into chunks, after checking its columns and numbering its series.

    The parameters mean what they mean for :func:`drevalpy.curation.curate`, which also lists the
    columns :class:`~drevalpy.errors.InvalidInputError` rejects. The chunks record the fit options, so
    :func:`~drevalpy.curation.fit_chunk` and :func:`~drevalpy.curation.collect` need none.

    :param table: Well-level table.
    :param replicate_fits: Whether to also fit every series on its own.
    :param min_doses: Minimum number of distinct doses for a series to be fitted.
    :param metadata: Columns of *table* to keep per series.
    :param normalize: Whether to apply median-centric normalization before fitting.
    :param fit_speed: Fitting thoroughness.
    :param max_chunk_size: Maximum number of curves in one chunk, the unit of parallel work.
    :returns: The plan, whose chunks :func:`~drevalpy.curation.fit_chunk` fits.
    """
    from drevalpy.curation._replicate_fits import tag_replicates
    from drevalpy.curation._series import number_series, validate_columns

    options = FitOptions(normalize=normalize, fit_speed=fit_speed, max_chunk_size=max_chunk_size)
    validate_columns(table, metadata)
    viability, series = number_series(table, metadata=metadata, min_doses=min_doses)
    tables = {Source.POOLED: viability}
    if replicate_fits:
        tables[Source.REPLICATE] = tag_replicates(viability)
    chunks = [chunk for fit, frame in tables.items() for chunk in split(frame, options, fit)]
    logger.info("Planned %d chunks for %d series", len(chunks), len(series))
    return Plan(replicate_fits, series, chunks)


def run_chunks(chunks: Sequence[Chunk], max_workers: int) -> dict[str, pd.DataFrame]:
    """Fit every chunk, in *max_workers* local processes.

    :param chunks: The chunks.
    :param max_workers: Number of processes; 1 fits in this process.
    :returns: Each chunk's fit, by chunk name.
    """
    if max_workers <= 1 or len(chunks) <= 1:
        return {chunk.name: fit_chunk(chunk) for chunk in chunks}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return dict(zip((chunk.name for chunk in chunks), pool.map(fit_chunk, chunks), strict=True))


def collect(plan: Plan, fitted: Mapping[str, pd.DataFrame]) -> anndata.AnnData:
    """Assemble the fitted chunks of *plan* into the curve AnnData, as :func:`~drevalpy.curation.curate` returns it.

    :param plan: The plan whose chunks were fitted.
    :param fitted: :func:`~drevalpy.curation.fit_chunk`'s result for every chunk of *plan*, by chunk name.
    :returns: See :func:`drevalpy.curation.curate`.
    :raises InvalidInputError: If a chunk's fit is missing; the error names the chunks.
    """
    import anndata

    from drevalpy.curation._anndata import build_anndata

    missing = [chunk.name for chunk in plan.chunks if chunk.name not in fitted]
    if missing:
        raise InvalidInputError(f"{len(missing)} chunk(s) have no fit: {missing[:5]}")
    pooled = _combine(plan, Source.POOLED, fitted)
    fitted_pooled = pooled[pooled[STATUS_COLUMN] == Status.FITTED.value].drop(columns=STATUS_COLUMN)
    adata = build_anndata(fitted_pooled) if not fitted_pooled.empty else anndata.AnnData()
    if plan.replicate_fits:
        from drevalpy.curation._replicate_fits import replicate_table, untag_replicates
        from drevalpy.data._replicate_fits import KEY

        adata.uns[KEY] = replicate_table(
            untag_replicates(_combine(plan, Source.REPLICATE, fitted)), pooled, plan.series
        )
    return adata


def _combine(plan: Plan, fit: Source, fitted: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine the fitted chunks of one fit."""
    chunks = [chunk for chunk in plan.chunks if chunk.fit == fit]
    return combine_fits(chunks, [fitted[chunk.name] for chunk in chunks])


def write_fitted(fitted: pd.DataFrame, path: UPath) -> None:
    """Write one chunk's fit as Parquet.

    :param fitted: :func:`~drevalpy.curation._fit.fit_chunk`'s result.
    :param path: The file.
    """
    fitted = fitted.rename(columns=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        fitted.to_parquet(handle, index=False)


def read_fitted(path: UPath) -> pd.DataFrame:
    """Read a chunk's fit written by :func:`write_fitted`.

    :param path: The file.
    :returns: The fit.
    """
    with path.open("rb") as handle:
        return pd.read_parquet(handle)
