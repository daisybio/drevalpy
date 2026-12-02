"""Fit dose-response curves chunk by chunk, so the chunks can run anywhere.

A fit has three steps, which :func:`drevalpy.curation.curate` runs in one process and
``drevalpy curation`` hands to a workflow manager one by one (:mod:`drevalpy.curation._plan`):

1. :func:`split` preprocesses a viability table into dose-range groups and splits each group
   into :class:`Chunk` of at most ``max_chunk_size`` curves (normalizing each group first, once
   over all of its curves, when asked to).
2. :func:`fit_chunk` fits one chunk with CurveCurator, single-core. A chunk carries only its
   curves, its group's description and the fit options, so it can be fitted on another machine;
   :meth:`Chunk.save` and :meth:`Chunk.load` are its file, one Parquet file whose schema metadata
   holds the description.
3. :func:`combine_fits` puts the fitted chunks of each group back together, applies the group's
   significance thresholds and returns one row per attempted curve.

Every way CurveCurator can fail to fit is turned into a row rather than a crash or a silent
gap:

* a curve CurveCurator drops (too many missing values) gets ``status = "fit_failed"`` and
  NaN metrics;
* a chunk in which it drops every curve ends with a bare ``exit()`` inside CurveCurator, which
  :func:`fit_chunk` turns into an empty result;
* a group left without any curve is skipped;
* a group with too few curves for the SAM significance thresholding keeps its fits, with NaN
  in the three columns that thresholding writes.

Significance thresholding runs once per group over all of its chunks, so the result does not
depend on the chunk size or on where the chunks ran.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from upath import UPath

from drevalpy.curation._series import split_names
from drevalpy.errors import InvalidInputError

logger = logging.getLogger(__name__)

#: Version of the files :meth:`Chunk.save` and :meth:`Plan.save <drevalpy.curation.Plan.save>` write; their ``load``
#: rejects others.
FORMAT_VERSION = 2

#: Parquet schema metadata key holding a chunk's description.
_CHUNK_KEY = b"drevalpy.curation.chunk"

#: Column of :func:`combine_fits`'s result telling whether a curve was fitted.
STATUS_COLUMN = "status"

#: Columns curve_curator's SAM thresholding writes; NaN when a group is too small for it.
_SAM_COLUMNS = ("Curve F_Value SAM Corrected", "Curve Relevance Score", "Curve Regulation")


class Status(StrEnum):
    """Whether a curve, or a replicate's series, was fitted."""

    FITTED = "fitted"
    FIT_FAILED = "fit_failed"
    TOO_FEW_DOSES = "too_few_doses"


class Source(StrEnum):
    """Which fit a chunk, or a replicate-fits row, comes from."""

    POOLED = "pooled"
    REPLICATE = "replicate"


class FitSpeed(StrEnum):
    """Fitting thoroughness levels curve_curator accepts.

    ``EXHAUSTIVE`` is the default and the only one the curation pipeline should use: ``FAST``
    takes a single shot from one initial guess, which is what made published pEC50 values
    depend on the starting point. The cheaper levels stay reachable because the test suite
    fits hundreds of curves whose exact parameters it does not assert.
    """

    FAST = "fast"
    STANDARD = "standard"
    EXHAUSTIVE = "exhaustive"
    BASINHOPPING = "basinhopping"


@dataclass(frozen=True)
class FitOptions:
    """How every curve is fitted; the same for the pooled and the replicate fits.

    Curves are fitted by ordinary least squares: the pinned curve_curator fork fails partway
    through an MLE fit (``_Model.fit_mle() got an unexpected keyword argument 'weights'``), so
    there is no fit type to choose. An unsupported *fit_speed* is rejected on construction, so
    plans and chunks read from disk are checked too.

    :param normalize: Whether to median-normalize each dose-range group before fitting.
    :param fit_speed: Fitting thoroughness; a string is converted to its :class:`FitSpeed`.
    :param max_chunk_size: Maximum number of curves per chunk.
    """

    normalize: bool = False
    fit_speed: FitSpeed = FitSpeed.EXHAUSTIVE
    max_chunk_size: int = 2000

    def __post_init__(self) -> None:
        """Reject an unusable *fit_speed* before any preprocessing happens.

        :raises InvalidInputError: If *fit_speed* is not a :class:`FitSpeed`.
        """
        try:
            object.__setattr__(self, "fit_speed", FitSpeed(self.fit_speed))
        except ValueError as exc:
            raise InvalidInputError(
                f"fit_speed={self.fit_speed!r} is not supported; expected one of {[speed.value for speed in FitSpeed]}."
            ) from exc


#: What a group is: ``n_experiments``, ``doses`` and ``n_replicates``, as :func:`preprocess` reports.
GroupInfo = dict


@dataclass(frozen=True)
class Chunk:
    """One unit of fitting work: up to ``max_chunk_size`` curves of one dose-range group.

    :param name: Unique name within its plan, such as ``pooled-00003``.
    :param fit: The fit the chunk belongs to.
    :param group: Index of its dose-range group within that fit.
    :param info: Its group's description.
    :param options: How its curves are fitted.
    :param frame: Its curves, in CurveCurator's wide format.
    """

    name: str
    fit: Source
    group: int
    info: GroupInfo
    options: FitOptions
    frame: pd.DataFrame

    def save(self, path: str | UPath) -> None:
        """Write the chunk as one Parquet file, its description in the schema metadata.

        Equal chunks give equal files.

        :param path: The file.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(self.frame, preserve_index=False)
        description = {
            "format": FORMAT_VERSION,
            "name": self.name,
            "fit": self.fit.value,
            "group": self.group,
            "info": self.info,
            "options": asdict(self.options),
        }
        metadata = {**(table.schema.metadata or {}), _CHUNK_KEY: json.dumps(description, sort_keys=True).encode()}
        with UPath(path).open("wb") as handle:
            pq.write_table(table.replace_schema_metadata(metadata), handle)

    @classmethod
    def load(cls, path: str | UPath) -> Chunk:
        """Read a chunk written by :meth:`save`.

        :param path: The file.
        :returns: The chunk.
        :raises ValueError: If the file is not a chunk of this format.
        """
        import pyarrow.parquet as pq

        path = UPath(path)
        with path.open("rb") as handle:
            table = pq.read_table(handle)
        raw = (table.schema.metadata or {}).get(_CHUNK_KEY)
        if raw is None:
            raise ValueError(f"{path} is not a curation chunk: its Parquet metadata has no {_CHUNK_KEY.decode()!r}")
        description = json.loads(raw)
        check_format(description, path)
        return cls(
            name=description["name"],
            fit=Source(description["fit"]),
            group=int(description["group"]),
            info=description["info"],
            options=FitOptions(**description["options"]),
            frame=table.to_pandas(),
        )


def check_format(description: dict, path: UPath) -> None:
    """Reject a plan or chunk file written in another format version.

    :param description: The description the file carries.
    :param path: The file, named in the error.
    :raises ValueError: If the description is of another :data:`FORMAT_VERSION`.
    """
    if description.get("format") != FORMAT_VERSION:
        raise ValueError(
            f"{path} has format {description.get('format')!r}, but this drevalpy reads format {FORMAT_VERSION}; "
            "plan and fit it with the same drevalpy version."
        )


def fit_chunk(chunk: Chunk) -> pd.DataFrame:
    """Fit the curves of one chunk with CurveCurator, on one core.

    CurveCurator ends a run with a bare ``exit()`` (``SystemExit(None)``) when missing values
    leave no curve to fit; that is a legitimate empty result.

    :param chunk: A chunk of a :func:`~drevalpy.curation.plan`.
    :returns: The fitted curves, or an empty frame if CurveCurator dropped every curve.
    :raises RuntimeError: If CurveCurator exits with a code other than ``None``.
    """
    from curve_curator import quantification

    from drevalpy.curation._normalize import restore_signal_quality

    start = time.time()
    try:
        result = quantification.run_pipeline(chunk.frame, fit_config(chunk.info, chunk.options, normalize=False))
    except SystemExit as exc:
        if exc.code is None:
            logger.warning("CurveCurator dropped all %d curves of a chunk (missing values)", len(chunk.frame))
            return pd.DataFrame()
        raise RuntimeError(f"CurveCurator exited with code {exc.code!r}") from exc
    logger.debug("Fitted %d curves in %.1fs", len(chunk.frame), time.time() - start)
    return restore_signal_quality(result)


def fit_config(info: GroupInfo, options: FitOptions, normalize: bool) -> dict:
    """Return the CurveCurator config for the group described by *info*, equivalent to a parsed TOML.

    A chunk is fitted with ``normalize=False``, because :func:`split` already normalized its group,
    once over all of its curves; the group's thresholds and report use ``options.normalize``. See
    :mod:`drevalpy.curation._normalize`.

    :param info: The group's description.
    :param options: How the curves are fitted.
    :param normalize: Whether CurveCurator normalizes the curves it is handed.
    :returns: The config.
    """
    from curve_curator.toml_parser import set_default_values

    doses = info["doses"]
    return set_default_values(
        {
            "__file__": {"Path": "/tmp/dummy.toml"},  # noqa: S108
            "Meta": {
                "id": "drevalpy",
                "description": "drevalpy curation",
                "condition": "",
                "treatment_time": "72 h",
            },
            "Experiment": {
                "experiments": list(range(info["n_experiments"])),
                "doses": doses,
                "dose_scale": "1e-06",
                "dose_unit": "uM",
                "control_experiment": list(range(info["n_replicates"])),
                "measurement_type": "OTHER",
                "data_type": "OTHER",
                "search_engine": "OTHER",
                "search_engine_version": "0",
            },
            "Paths": {
                "input_file": "/tmp/input.tsv",  # noqa: S108
                "curves_file": "/tmp/curves.tsv",  # noqa: S108
                "normalization_file": "/tmp/norm.txt",  # noqa: S108
                "mad_file": "/tmp/mad.txt",  # noqa: S108
                "dashboard": "/tmp/dashboard.html",  # noqa: S108
            },
            "Processing": {
                "available_cores": 1,
                "max_missing": max(len(doses) - 5, 0),
                "imputation": False,
                "normalization": normalize,
            },
            "Curve Fit": {
                "type": "OLS",
                "speed": options.fit_speed.value,
                "max_iterations": 1000,
                "interpolation": False,
                "control_fold_change": True,
            },
            "F Statistic": {
                "optimized_dofs": True,
                "alpha": 0.05,
                "fc_lim": 0.45,
            },
        }
    )


def split(viability: pd.DataFrame, options: FitOptions, fit: Source) -> list[Chunk]:
    """Split a viability table into the chunks that are fitted independently.

    Each dose-range group becomes chunks of at most ``options.max_chunk_size`` curves. With
    ``options.normalize`` the group is normalized first, once over all of its curves.

    :param viability: Long table with ``sample``, ``drug``, ``concentration``, ``intensity`` and
        optionally an integer ``replicate`` per pair, one measurement per dose and replicate.
    :param options: How the curves are fitted.
    :param fit: The fit the table is for; it names the chunks, such as ``pooled-00003``.
    :returns: The chunks, none for an empty table.
    """
    from drevalpy.curation._normalize import normalize_group
    from drevalpy.curation._preprocess import preprocess

    if viability.empty:
        return []
    chunks: list[Chunk] = []
    for group, (frame, info) in enumerate(preprocess(viability)):
        if options.normalize:
            frame = normalize_group(frame, fit_config(info, options, normalize=True))
        n_chunks = max(1, math.ceil(len(frame) / options.max_chunk_size))
        for part in np.array_split(frame, n_chunks):
            chunks.append(
                Chunk(f"{fit.value}-{len(chunks):05d}", fit, group, info, options, part.reset_index(drop=True))
            )
    return chunks


def combine_fits(chunks: Sequence[Chunk], fitted: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Combine the fitted chunks of one fit into one row per attempted curve.

    :param chunks: :func:`split`'s chunks.
    :param fitted: :func:`fit_chunk`'s result for each chunk, in the same order.
    :returns: ``sample``, ``drug``, :data:`STATUS_COLUMN` and the metric columns of
        :func:`drevalpy.curation._postprocess.postprocess` (``regulation`` as text), NaN where
        the fit failed; only the first three columns when there were no chunks.
    """
    from drevalpy.curation._postprocess import postprocess

    if not chunks:
        return pd.DataFrame(columns=pd.Index(["sample", "drug", STATUS_COLUMN]))
    frames = _assemble_groups(chunks, fitted)
    metrics = postprocess(frames) if frames else None
    return _with_status(metrics, chunks)


def _assemble_groups(chunks: Sequence[Chunk], fitted: Sequence[pd.DataFrame]) -> list[pd.DataFrame]:
    """Put the chunks of each group back together and apply its significance thresholds."""
    configs = {
        chunk.group: fit_config(chunk.info, chunk.options, chunk.options.normalize)
        for chunk in {chunk.group: chunk for chunk in chunks}.values()
    }
    group_results: dict[int, list[pd.DataFrame]] = {group: [] for group in configs}
    for chunk, fitted_df in zip(chunks, fitted, strict=True):
        if not fitted_df.empty:
            group_results[chunk.group].append(fitted_df)

    frames: list[pd.DataFrame] = []
    for group, config in configs.items():
        if not group_results[group]:
            logger.warning("Group %d: CurveCurator dropped every curve (missing values), skipping", group)
            continue
        frames.append(_thresholded(pd.concat(group_results[group], ignore_index=True), config, group))
    return frames


def _thresholded(assembled: pd.DataFrame, config: dict, group: int) -> pd.DataFrame:
    """Apply a group's significance thresholds, or NaN the SAM columns if it is too small for them."""
    from curve_curator import thresholding

    try:
        return thresholding.apply_significance_thresholds(assembled, config)
    except ValueError as exc:
        if "number of model parameters" not in str(exc):
            raise
    logger.warning("Group %d: too few curves (%d) for significance thresholding, skipping SAM", group, len(assembled))
    for column in _SAM_COLUMNS:
        assembled[column] = np.nan
    return assembled


def _with_status(metrics: pd.DataFrame | None, chunks: Sequence[Chunk]) -> pd.DataFrame:
    """Add a ``fit_failed`` row for every attempted curve missing from *metrics*."""
    attempted = pd.Index(pd.concat([chunk.frame["Name"] for chunk in chunks], ignore_index=True)).unique()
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
