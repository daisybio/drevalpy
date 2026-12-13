"""A curation in three steps that can run in one process or as separate jobs.

:func:`plan` numbers the series of a well table and splits the pooled fit (and, with replicate
fits, the per-series fit) into chunks; :func:`fit_chunk` fits one chunk; :func:`collect` turns the
fitted chunks into the curve AnnData. The plan always carries the series table, whether or not
the series are also fitted on their own. :func:`drevalpy.curation.curate` runs the three steps in
local processes; ``drevalpy curation plan``, ``fit-chunk`` and ``collect``
(:mod:`drevalpy.cli.curation`) run them as separate jobs, with Parquet files in between.

A **chunk** is up to ``max_chunk_size`` curves of one concentration-range group, in CurveCurator's wide
frame (:mod:`drevalpy.curation._curvecurator`). Its ``attrs`` hold what fitting and collecting it
need and nothing else: the fit it belongs to (``"pooled"`` or ``"replicate"``), the index of its
group within that fit, the group's concentrations and number of replicates, and the fit speed. pandas
writes ``attrs`` into the Parquet file, so a chunk file is self-contained and equal chunks are
equal files: a workflow manager that caches tasks by input content refits only the chunks whose
curves or options changed.

A group is normalized once over all of its curves, before it is split, and its significance
thresholds run once over all of its fitted chunks, so the result does not depend on the chunk
size or on where the chunks ran.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from upath import UPath

from drevalpy.curation import _curvecurator
from drevalpy.curation._curvecurator import DEFAULT_FIT_SPEED, STATUS_COLUMN, FitSpeed, Status
from drevalpy.curation._metrics import COMPOSITION_LAYERS, build_anndata, postprocess, with_ranges
from drevalpy.curation._replicate_fits import POOLED, REPLICATE, replicate_table, tag_replicates, untag_replicates
from drevalpy.curation._series import DEFAULT_MIN_CONCENTRATIONS, number_series, split_names, validate_columns
from drevalpy.errors import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import anndata

logger = logging.getLogger(__name__)

_CHUNKS_DIRECTORY = "chunks"
_SERIES_FILE = "series.parquet"
#: The ``attrs`` key of the series table that records the plan was made with replicate fits (Parquet keeps it).
_REPLICATE_FITS_ATTR = "replicate_fits"

#: Most curves in one chunk, unless the caller asks for another number.
DEFAULT_MAX_CHUNK_SIZE = 2000


class Plan(NamedTuple):
    """The work of one curation, before any curve is fitted.

    :param chunks: Every chunk of both fits, by name, such as ``pooled-00003``.
    :param series: The series table of :func:`drevalpy.curation._series.number_series`, always: the pooled
        curves' concentration ranges and compositions and the replicate-fits table come from it. Its ``attrs``
        record whether every series is also fitted on its own.
    """

    chunks: dict[str, pd.DataFrame]
    series: pd.DataFrame

    def save(self, directory: str | Path) -> None:
        """Write each chunk to ``<directory>/chunks/<name>.parquet`` and the series table to ``series.parquet``.

        :param directory: Plan directory, created if missing.
        """
        root = UPath(directory)
        for name, chunk in self.chunks.items():
            write_frame(chunk, root / _CHUNKS_DIRECTORY / f"{name}.parquet")
        write_frame(self.series, root / _SERIES_FILE)

    @classmethod
    def load(cls, directory: str | Path) -> Plan:
        """Read a plan written by :meth:`save`.

        :param directory: Plan directory.
        :returns: The plan, with the chunks in name order.
        :raises InvalidInputError: If the directory has no series table.
        """
        root = UPath(directory)
        chunks = {path.stem: read_frame(path) for path in sorted((root / _CHUNKS_DIRECTORY).glob("*.parquet"))}
        series = root / _SERIES_FILE
        if not series.exists():
            raise InvalidInputError(f"{series} not found: not a plan directory, or one written by an older drevalpy")
        return cls(chunks, read_frame(series))


def write_frame(frame: pd.DataFrame, path: str | Path) -> None:
    """Write *frame*, with its ``attrs``, as a Parquet file, creating the parent directory.

    :param frame: The chunk, fit or series table.
    :param path: Output file.
    """
    file = UPath(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as handle:
        frame.rename(columns=str).to_parquet(handle, index=False)


def read_frame(path: str | Path) -> pd.DataFrame:
    """Read a Parquet file written by :func:`write_frame`.

    :param path: The file.
    :returns: The frame, with its ``attrs``.
    """
    with UPath(path).open("rb") as handle:
        return pd.read_parquet(handle)


def plan(
    table: pd.DataFrame,
    *,
    replicate_fits: bool = False,
    min_concentrations: int = DEFAULT_MIN_CONCENTRATIONS,
    metadata: Sequence[str] = (),
    normalize: bool = False,
    fit_speed: FitSpeed | str = DEFAULT_FIT_SPEED,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> Plan:
    """Split the curation of a well table into chunks, after checking its columns and numbering its series.

    The parameters mean what they mean for :func:`drevalpy.curation.curate`, which also lists the
    columns, and an unsupported *fit_speed*, :class:`~drevalpy.errors.InvalidInputError` rejects.
    The chunks record their fit options, so :func:`~drevalpy.curation.fit_chunk` and
    :func:`~drevalpy.curation.collect` need none.

    :param table: Well-level table.
    :param replicate_fits: Whether to also fit every series on its own.
    :param min_concentrations: Minimum number of distinct concentrations for a series to be fitted.
    :param metadata: Columns of *table* to keep per series.
    :param normalize: Whether to apply median-centric normalization before fitting.
    :param fit_speed: Fitting thoroughness.
    :param max_chunk_size: Maximum number of curves in one chunk, the unit of parallel work.
    :returns: The plan, whose chunks :func:`~drevalpy.curation.fit_chunk` fits.
    """
    fit_speed = FitSpeed(fit_speed)
    validate_columns(table, metadata)
    viability, series = number_series(table, metadata=metadata, min_concentrations=min_concentrations)
    chunks = split(viability, POOLED, fit_speed, normalize, max_chunk_size)
    if replicate_fits:
        chunks |= split(tag_replicates(viability), REPLICATE, fit_speed, normalize, max_chunk_size)
    series.attrs[_REPLICATE_FITS_ATTR] = replicate_fits
    logger.info("Planned %d chunks for %d series", len(chunks), len(series))
    return Plan(chunks, series)


def split(
    viability: pd.DataFrame, fit: str, fit_speed: FitSpeed, normalize: bool, max_chunk_size: int
) -> dict[str, pd.DataFrame]:
    """Split one fit's viability table into its chunks.

    With *normalize*, each concentration-range group is normalized first, once over all of its curves.

    :param viability: Long table with ``sample``, ``drug``, ``concentration``, ``intensity`` and
        optionally an integer ``replicate`` per pair, one measurement per concentration and replicate.
    :param fit: The fit the table is for, ``"pooled"`` or ``"replicate"``.
    :param fit_speed: Fitting thoroughness.
    :param normalize: Whether to median-normalize each group.
    :param max_chunk_size: Maximum number of curves per chunk.
    :returns: The chunks, by name (``<fit>-<index>``); none for an empty table.
    """
    if viability.empty:
        return {}
    chunks: dict[str, pd.DataFrame] = {}
    for group, (frame, concentrations, n_replicates) in enumerate(_curvecurator.concentration_range_groups(viability)):
        if normalize:
            frame = _curvecurator.normalize(frame, _curvecurator.config(concentrations, n_replicates, fit_speed))
        n_chunks = max(1, math.ceil(len(frame) / max_chunk_size))
        for rows in np.array_split(np.arange(len(frame)), n_chunks):
            chunk = frame.iloc[rows].reset_index(drop=True)
            chunk.attrs = {
                "fit": fit,
                "group": group,
                "concentrations": concentrations,
                "n_replicates": n_replicates,
                "fit_speed": fit_speed.value,
            }
            chunks[f"{fit}-{len(chunks):05d}"] = chunk
    return chunks


def _config(chunk: pd.DataFrame) -> dict:
    """Return the CurveCurator config of the group *chunk* belongs to."""
    return _curvecurator.config(
        chunk.attrs["concentrations"], chunk.attrs["n_replicates"], FitSpeed(chunk.attrs["fit_speed"])
    )


def fit_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Fit the curves of one chunk with CurveCurator, on one core.

    :param chunk: A chunk of a :func:`~drevalpy.curation.plan`.
    :returns: The fitted curves, or an empty frame if CurveCurator dropped every curve; see
        :func:`drevalpy.curation._curvecurator.fit`.
    """
    frame = chunk.copy()
    frame.attrs.clear()
    return _curvecurator.fit(frame, _config(chunk))


def run_chunks(chunks: Mapping[str, pd.DataFrame], max_workers: int) -> dict[str, pd.DataFrame]:
    """Fit every chunk, in *max_workers* local processes.

    :param chunks: The chunks, by name.
    :param max_workers: Number of processes; 1 fits in this process.
    :returns: Each chunk's fit, by chunk name.
    """
    if max_workers <= 1 or len(chunks) <= 1:
        return {name: fit_chunk(chunk) for name, chunk in chunks.items()}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return dict(zip(chunks, pool.map(fit_chunk, chunks.values()), strict=True))


def collect(plan: Plan, fitted: Mapping[str, pd.DataFrame]) -> anndata.AnnData:
    """Assemble the fitted chunks of *plan* into the curve AnnData, as :func:`~drevalpy.curation.curate` returns it.

    :param plan: The plan whose chunks were fitted.
    :param fitted: :func:`~drevalpy.curation.fit_chunk`'s result for every chunk of *plan*, by chunk name.
    :returns: See :func:`drevalpy.curation.curate`.
    :raises InvalidInputError: If a chunk's fit is missing; the error names the chunks.
    """
    import anndata

    missing = [name for name in plan.chunks if name not in fitted]
    if missing:
        raise InvalidInputError(f"{len(missing)} chunk(s) have no fit: {missing[:5]}")
    pooled = combine(plan.chunks, fitted, POOLED)
    pooled = _with_composition(pooled, plan.series)
    fitted_pooled = pooled[pooled[STATUS_COLUMN] == Status.FITTED.value].drop(columns=STATUS_COLUMN)
    adata = build_anndata(fitted_pooled) if not fitted_pooled.empty else anndata.AnnData()
    if plan.series.attrs.get(_REPLICATE_FITS_ATTR):
        from drevalpy.data._replicate_fits import KEY

        own = untag_replicates(combine(plan.chunks, fitted, REPLICATE))
        adata.uns[KEY] = replicate_table(own, pooled, plan.series)
    if adata.n_vars:
        from drevalpy.data import add_harmonized_auc

        add_harmonized_auc(adata)
    return adata


def _with_composition(pooled: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """Add the pooled curves' concentration range, range metrics and composition, from their eligible series.

    The range is the widest of the series' ranges. ``n_series`` counts the eligible series and
    ``n_cultures``, ``n_plates`` and ``n_screens`` the distinct non-missing values among them, NaN where
    none of the series records that level.

    :param pooled: :func:`combine`'s pooled fit, with the ``sample`` and ``drug`` labels.
    :param series: The series table.
    :returns: *pooled* with :data:`~drevalpy.curation._metrics.RANGE_METRICS` and
        :data:`~drevalpy.curation._metrics.COMPOSITION_LAYERS` added.
    """
    if "pEC50" not in pooled.columns:
        return pooled
    pair = ["sample", "drug"]
    eligible = series[series["eligible"].to_numpy(dtype=bool)].rename(
        columns={"native_sample": "sample", "native_drug": "drug"}
    )
    eligible = eligible.assign(sample=eligible["sample"].astype(str), drug=eligible["drug"].astype(str))
    grouped = eligible.groupby(pair, observed=True)
    composition = grouped.agg(
        min_concentration=("min_concentration", "min"),
        max_concentration=("max_concentration", "max"),
        n_series=("series_key", "size"),
    )
    for layer, level in zip(COMPOSITION_LAYERS[1:], ("culture", "plate", "screen"), strict=True):
        count = grouped[level].nunique()
        composition[layer] = count.where(count > 0)
    composition = composition.astype(float).reset_index()
    pooled = pooled.copy()
    pooled[pair] = pooled[pair].astype(str)
    pooled = with_ranges(pooled, composition, pair)
    return pooled.merge(composition[[*pair, *COMPOSITION_LAYERS]], on=pair, how="left")


def combine(chunks: Mapping[str, pd.DataFrame], fitted: Mapping[str, pd.DataFrame], fit: str) -> pd.DataFrame:
    """Combine the fitted chunks of one fit into one row per attempted curve.

    :param chunks: The chunks of a plan, by name.
    :param fitted: The fit of every chunk, by name.
    :param fit: The fit to combine, ``"pooled"`` or ``"replicate"``.
    :returns: ``sample``, ``drug``, :data:`~drevalpy.curation._curvecurator.STATUS_COLUMN` and the
        metric columns of :func:`drevalpy.curation._metrics.postprocess` (``regulation`` as
        text), NaN where the fit failed; only the first three columns when the fit has no chunks.
    """
    names = [name for name, chunk in chunks.items() if chunk.attrs["fit"] == fit]
    if not names:
        return pd.DataFrame(columns=pd.Index(["sample", "drug", STATUS_COLUMN]))
    groups: dict[int, list[str]] = {}
    for name in names:
        groups.setdefault(chunks[name].attrs["group"], []).append(name)
    frames = []
    for group, members in groups.items():
        parts = [fitted[name] for name in members if not fitted[name].empty]
        if not parts:
            logger.warning("Group %d: CurveCurator dropped every curve (missing values), skipping", group)
            continue
        frames.append(_curvecurator.threshold(pd.concat(parts, ignore_index=True), _config(chunks[members[0]])))
    return _with_status(postprocess(frames) if frames else None, [chunks[name] for name in names])


def _with_status(metrics: pd.DataFrame | None, chunks: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Add a ``fit_failed`` row for every attempted curve missing from *metrics*."""
    attempted = pd.Index(pd.concat([chunk["Name"] for chunk in chunks], ignore_index=True)).unique()
    frame = split_names(attempted.to_series()).reset_index(drop=True)
    if metrics is None or metrics.empty:
        frame[STATUS_COLUMN] = Status.FIT_FAILED.value
        return frame
    metrics = metrics.drop_duplicates(subset=["sample", "drug"], keep="first")
    out = frame.merge(metrics, on=["sample", "drug"], how="left", indicator=True)
    out[STATUS_COLUMN] = np.where(out.pop("_merge") == "both", Status.FITTED.value, Status.FIT_FAILED.value)
    n_failed = int((out[STATUS_COLUMN] == Status.FIT_FAILED.value).sum())
    if n_failed:
        logger.info("%d of %d attempted curves were dropped by CurveCurator", n_failed, len(out))
    return out
