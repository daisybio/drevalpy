"""Turn well-level measurements into numbered concentration series, the unit every replicate fit is made of.

A **series** is one concentration series of one pair: the wells that share a value of the
input's ``replicate`` column (typically one plate) within one ``culture``. Without that
column every pair has one series per culture. Defining a series by a label rather than by
counting duplicate wells per concentration is what keeps a missing well from shifting part of one
plate's series into another's.

:func:`number_series` holds every rule about series:

* **Labels.** ``sample`` and ``drug`` become string labels (integral floats lose their ``.0``,
  so a ``DRUG_ID`` read as ``float64`` still reads ``"1001"``). A label containing ``|`` is
  rejected, because CurveCurator packs both labels into one ``Name`` with it.
* **Repeat blocks.** When every concentration of a series appears exactly ``k >= 2`` times, the wells
  are ordered by the ``position`` column and split into ``k`` standalone series, keyed
  ``<replicate>#<block>``. Any other repetition (only some concentrations repeated, or a single
  concentration repeated) is averaged per concentration, as is all repetition without ``position``.
* **Short series.** A series with fewer than ``min_concentrations`` distinct concentrations cannot be fitted on
  its own (CurveCurator needs ``5 - R`` non-missing values per curve), and as an extra pooled
  replicate its empty columns would count as missing for the whole pair. It is left out of the
  viability table and kept in the series table with ``eligible = False``.
* **Numbering.** Within a pair, ``biological_replicate`` is ``0..m-1`` over the distinct
  ``culture`` values (sorted), and ``technical_replicate`` is ``0..k-1`` over the series of
  one culture, ordered by series key. The flat ``replicate`` is ``0..n-1`` per pair in
  (biological, technical) order, eligible series first and then the short ones, so the
  viability table's replicates are contiguous.
* **Hierarchy and conditions.** The optional :data:`HIERARCHY_COLUMNS` (``screen``, ``culture``,
  ``plate``, ``date``) place a series in the replicate hierarchy: one culture is one independently
  seeded culture, whose series are technical replicates of each other, while different cultures of a
  pair are biological replicates. Without a ``culture`` column every series of a pair shares one
  culture. The :data:`CONDITION_COLUMNS` (``assay``, ``duration_h``, ``seeding_density``) describe the
  assay. Each of these holds one value per series: the non-missing values within a series (after
  repeat-block splitting) must agree, missing wells are ignored, and a series without any value gets a
  missing one (never ``""``). ``date`` is an ISO day (``YYYY-MM-DD`` string or a date value), ``assay`` is one
  of :data:`ASSAYS`, and ``duration_h`` and ``seeding_density`` are positive numbers.
* **Concentration range.** ``min_concentration`` and ``max_concentration`` are the extremes of the series'
  averaged concentrations (µM), recorded for every series, eligible or not.
* **Metadata.** The ``metadata`` columns are lowercased and kept per series; a series spanning
  several values keeps them ``;``-joined.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from drevalpy.errors import InvalidInputError

#: Columns of the viability table :func:`number_series` returns, the input of the pooled fit.
VIABILITY_COLUMNS = ["drug", "sample", "concentration", "intensity", "replicate"]

#: Columns that identify a series.
SERIES_ID_COLUMNS = [
    "native_sample",
    "native_drug",
    "replicate",
    "series_key",
    "screen",
    "culture",
    "plate",
    "date",
    "biological_replicate",
    "technical_replicate",
]

#: Columns of the series table before the metadata columns. ``n_doses`` counts the distinct
#: concentrations of a series, under the name the published datasets carry.
SERIES_COLUMNS = [
    *SERIES_ID_COLUMNS,
    "assay",
    "duration_h",
    "seeding_density",
    "n_doses",
    "min_concentration",
    "max_concentration",
    "eligible",
]

#: Input columns: the required ones, then the optional ones.
REQUIRED_COLUMNS = ("sample", "drug", "concentration", "intensity")

#: Optional input columns that place a series in the replicate hierarchy, coarsest first: the
#: screening run or project, one seeding of the sample (series of one culture are technical
#: replicates, different cultures biological ones), the assay plate, and the ISO day
#: (``YYYY-MM-DD``) of the culture's seeding or treatment. Each holds one value per series.
HIERARCHY_COLUMNS = ("screen", "culture", "plate", "date")

#: Optional input columns with the assay conditions of a series, one value per series: the
#: readout (one of :data:`ASSAYS`), the drug exposure in hours, and the cells seeded per well.
CONDITION_COLUMNS = ("assay", "duration_h", "seeding_density")

#: The readouts ``assay`` may name.
ASSAYS = ("CellTiter-Glo", "Syto60", "resazurin", "MTS", "PRISM")

#: Per-series concentration range columns of the series table, in µM, after averaging.
RANGE_COLUMNS = ("min_concentration", "max_concentration")

#: Optional input columns: the hierarchy, the replicate label (series key), the well position and the conditions.
OPTIONAL_COLUMNS = (*HIERARCHY_COLUMNS, "replicate", "position", *CONDITION_COLUMNS)

#: Fewest distinct concentrations a series needs to be fitted, unless the caller asks for another number.
DEFAULT_MIN_CONCENTRATIONS = 4

#: Separator CurveCurator packs the two labels into its ``Name`` column with.
LABEL_SEPARATOR = "|"

_VALUE_SEPARATOR = ";"
_BLOCK_SEPARATOR = "#"
_GROUP = ["sample", "drug", "culture", "series_key"]
_KEYS = ["culture", "series_key"]
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_PER_SERIES_STRINGS = ("screen", "plate", "date", "assay")
_PER_SERIES_NUMBERS = ("duration_h", "seeding_density")


def number_series(
    df: pd.DataFrame, *, metadata: Sequence[str] = (), min_concentrations: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group wells into numbered series and average repeated concentrations.

    Rows missing a label, concentration or intensity are dropped. Series are keyed by sample, drug,
    ``culture`` and series key; ``biological_replicate`` numbers the sorted distinct cultures of a pair
    and ``technical_replicate`` the series within a culture. The hierarchy and condition columns are
    reduced to one value per series and the series' concentration range is recorded (see the module
    docstring). A label containing :data:`LABEL_SEPARATOR`, an invalid ``date``, ``assay``, ``duration_h``
    or ``seeding_density`` value, or one of those columns or ``screen`` or ``plate`` taking several values
    within one series raises :class:`~drevalpy.errors.InvalidInputError`.

    :param df: Well-level frame with the :data:`REQUIRED_COLUMNS`, any of the
        :data:`OPTIONAL_COLUMNS`, and the *metadata* columns.
    :param metadata: Columns to keep per series in the series table.
    :param min_concentrations: Minimum number of distinct concentrations for a series to be fitted.
    :returns: The viability table and the series table. The viability table has exactly
        :data:`VIABILITY_COLUMNS`, eligible series only, with ``replicate`` numbered per pair. The
        series table has one row per series: :data:`SERIES_COLUMNS`, then the lowercased metadata columns.
    """
    frame = _wells(df, metadata)
    if "position" in df.columns:
        frame = _split_repeat_blocks(frame)

    averaged = _str_keys(
        frame.groupby([*_GROUP, "concentration"], observed=True, sort=False)["intensity"].mean().reset_index()
    )
    series = _series_table(frame, averaged, metadata, min_concentrations=min_concentrations)

    eligible = series.loc[series["eligible"], ["native_sample", "native_drug", *_KEYS, "replicate"]]
    viability = averaged.merge(
        eligible.rename(columns={"native_sample": "sample", "native_drug": "drug"}), on=_GROUP, how="inner"
    )
    viability = viability.sort_values(["sample", "drug", "replicate", "concentration"], kind="stable")
    viability = viability[VIABILITY_COLUMNS].reset_index(drop=True)
    viability["sample"] = viability["sample"].astype(str)
    viability["drug"] = viability["drug"].astype(str)
    viability["replicate"] = viability["replicate"].astype("int64")
    series["culture"] = _as_missing(series["culture"])  # "" is only the internal key of an absent culture
    return viability, series


def split_names(names: pd.Series) -> pd.DataFrame:
    """Split CurveCurator ``Name`` values, as packed with :data:`LABEL_SEPARATOR`, into their two labels.

    :param names: ``Name`` values, each ``<sample>|<drug>``.
    :returns: Frame with the string columns ``sample`` and ``drug``, in the order of *names*.
    """
    labels = names.str.split(LABEL_SEPARATOR, n=1, expand=True)
    labels.columns = pd.Index(["sample", "drug"])
    return labels


def _str_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast the culture and series keys of a grouped frame to plain strings, for merging."""
    return frame.astype({column: str for column in _KEYS})


def _wells(df: pd.DataFrame, metadata: Sequence[str]) -> pd.DataFrame:
    """Label the pair, drop incomplete rows, and build the series and culture keys and the per-series columns."""
    frame = pd.DataFrame(
        {
            "sample": _label_column(df["sample"]),
            "drug": _label_column(df["drug"]),
            "concentration": pd.to_numeric(df["concentration"], errors="coerce"),
            "intensity": pd.to_numeric(df["intensity"], errors="coerce"),
        },
        index=df.index,
    )
    frame["series_key"] = _key(df, "replicate")
    frame["culture"] = _key(df, "culture")
    for column in _PER_SERIES_STRINGS:
        if column in df.columns:
            frame[column] = _strings(df[column], column)
    for column in _PER_SERIES_NUMBERS:
        if column in df.columns:
            frame[column] = _positive(df[column], column)
    for column in metadata:
        frame[f"meta:{column}"] = _as_category(df[column])
    if "position" in df.columns:
        frame["_position"] = df["position"].to_numpy()
    frame = frame.dropna(subset=["sample", "drug", "concentration", "intensity"])
    frame["concentration"] = frame["concentration"].astype(float).round(10)
    frame["sample"] = frame["sample"].cat.remove_unused_categories()
    frame["drug"] = frame["drug"].cat.remove_unused_categories()
    return frame


def _label_column(values: pd.Series) -> pd.Categorical:
    """Render the ``sample`` or ``drug`` column as categorical strings, missing entries left missing.

    :param values: The column, which may be numeric.
    :returns: The labels as categorical strings, integral floats without their decimal part.
    :raises InvalidInputError: If any label contains :data:`LABEL_SEPARATOR`.
    """
    labels = _as_category(values)
    offenders = sorted(label for label in labels.categories if LABEL_SEPARATOR in label)
    if offenders:
        raise InvalidInputError(
            f"{len(offenders)} label(s) of {values.name!r} contain {LABEL_SEPARATOR!r}, which CurveCurator uses "
            f"to pack sample and drug into one label: {offenders[:5]}"
        )
    return labels


def _render(value: object) -> str:
    """Render one label, key or metadata value as a string, dropping a float's ``.0``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _as_category(values: pd.Series) -> pd.Categorical:
    """Render a column as categorical strings (integral floats lose their ``.0``), keeping missing values."""
    codes, uniques = pd.factorize(values)
    if len(uniques) == 0:
        return pd.Categorical.from_codes(codes, categories=pd.Index([], dtype=object))
    rendered = np.array([_render(value) for value in uniques], dtype=object)
    labels, inverse = np.unique(rendered.astype(str), return_inverse=True)
    mapped = np.where(codes >= 0, inverse[np.maximum(codes, 0)], -1)
    return pd.Categorical.from_codes(mapped, categories=pd.Index(labels, dtype=object))


def _strings(values: pd.Series, column: str) -> pd.Categorical:
    """Render a per-series string column as categorical strings, validating ``date`` and ``assay``.

    :param values: The column.
    :param column: Its name.
    :returns: The values as categorical strings, missing entries left missing.
    :raises InvalidInputError: If a ``date`` is no ISO day or an ``assay`` is not in :data:`ASSAYS`.
    """
    if column == "date":
        return _dates(values)
    labels = _as_category(values)
    if column == "assay":
        unknown = [label for label in labels.categories if label not in ASSAYS]
        if unknown:
            raise InvalidInputError(f"Unknown assay value(s) {unknown[:5]}; valid assays are {list(ASSAYS)}.")
    return labels


def _dates(values: pd.Series) -> pd.Categorical:
    """Render a ``date`` column as categorical ``YYYY-MM-DD`` strings.

    :param values: Strings ``YYYY-MM-DD`` or date, datetime or Timestamp values.
    :returns: The days as categorical ISO strings, missing entries left missing.
    :raises InvalidInputError: If a value is neither.
    """
    codes, uniques = pd.factorize(values)
    days = []
    bad = []
    for value in uniques:
        day = _iso_day(value)
        if day is None:
            bad.append(value)
        days.append(day)
    if bad:
        raise InvalidInputError(f"Invalid date value(s) {bad[:5]}; dates must be ISO days (YYYY-MM-DD).")
    if not days:
        return pd.Categorical.from_codes(codes, categories=pd.Index([], dtype=object))
    labels, inverse = np.unique(np.asarray(days, dtype=object).astype(str), return_inverse=True)
    mapped = np.where(codes >= 0, inverse[np.maximum(codes, 0)], -1)
    return pd.Categorical.from_codes(mapped, categories=pd.Index(labels, dtype=object))


def _iso_day(value: object) -> str | None:
    """Return *value* as ``YYYY-MM-DD``, or ``None`` if it is not a valid ISO day."""
    if isinstance(value, datetime.date):  # also datetime and Timestamp
        return value.strftime("%Y-%m-%d") if value.year >= 1000 else None
    if isinstance(value, str) and _ISO_DAY.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return None
        return value
    return None


def _positive(values: pd.Series, column: str) -> np.ndarray:
    """Return a per-series numeric column as float64, NaN where missing.

    :param values: The column's per-series values.
    :param column: Column name, for the error message.
    :returns: The values as float64, NaN where missing.
    :raises InvalidInputError: If a value is not numeric, or not a positive finite number.
    """
    try:
        numbers = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError) as error:
        raise InvalidInputError(f"Column {column!r} must be numeric: {error}") from error
    present = numbers[~np.isnan(numbers)]
    bad = present[~((present > 0) & np.isfinite(present))]
    if len(bad):
        raise InvalidInputError(f"Column {column!r} must be positive where present; got {np.unique(bad)[:5].tolist()}.")
    return numbers


def _key(df: pd.DataFrame, column: str) -> pd.Categorical:
    """Render *column* as an internal string key; missing values, and a missing column, render as ``""``."""
    if column not in df.columns:
        return pd.Categorical.from_codes(np.zeros(len(df), dtype=np.int64), categories=[""])
    part = _as_category(df[column])
    labels = np.asarray(["", *map(str, part.categories)], dtype=object)
    unique_labels, inverse = np.unique(labels.astype(str), return_inverse=True)
    return pd.Categorical.from_codes(inverse[part.codes + 1], categories=pd.Index(unique_labels, dtype=object))


def _split_repeat_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    """Split series whose concentrations (two or more) all repeat ``k >= 2`` times into ``k`` series, by position."""
    repeats = frame.groupby([*_GROUP, "concentration"], observed=True).agg(n=("intensity", "size")).reset_index()
    stats = repeats.groupby(_GROUP, observed=True)["n"].agg(["min", "max", "size"])
    # A single concentration repeated k times (a one-concentration control compound) is no series to split.
    repeated = stats[(stats["min"] == stats["max"]) & (stats["min"] >= 2) & (stats["size"] >= 2)].index
    if repeated.empty:
        return frame
    mask = pd.MultiIndex.from_frame(frame[_GROUP]).isin(repeated)
    split = frame.loc[mask].sort_values([*_GROUP, "concentration", "_position"], kind="stable")
    block = split.groupby([*_GROUP, "concentration"], observed=True).cumcount()
    keys = split["series_key"].astype(str) + _BLOCK_SEPARATOR + block.astype(str)
    out = frame.copy()
    out["series_key"] = out["series_key"].astype(object)
    out.loc[split.index, "series_key"] = keys
    out["series_key"] = out["series_key"].astype(str).astype("category")
    return out


def _series_table(
    frame: pd.DataFrame, averaged: pd.DataFrame, metadata: Sequence[str], *, min_concentrations: int
) -> pd.DataFrame:
    """One row per series: numbering, hierarchy, conditions, concentration range and metadata."""
    series = _str_keys(frame.groupby(_GROUP, observed=True, sort=False).size().reset_index()[_GROUP])
    stats = (
        averaged.groupby(_GROUP, observed=True, sort=False)["concentration"]
        .agg(n_doses="size", min_concentration="min", max_concentration="max")
        .reset_index()
    )
    series = series.merge(stats, on=_GROUP, how="left")
    series["eligible"] = series["n_doses"] >= min_concentrations

    series = series.sort_values(["sample", "drug", "culture", "series_key"], kind="stable")
    within = series.groupby(["sample", "drug", "culture"], observed=True, sort=False)
    series["technical_replicate"] = within.cumcount().astype("int32")
    first_of_culture = (series["technical_replicate"] == 0).astype("int32")
    pair_starts = first_of_culture.groupby([series["sample"], series["drug"]], observed=True, sort=False).cumsum()
    series["biological_replicate"] = (pair_starts - 1).astype("int32")

    series = series.sort_values(
        ["sample", "drug", "eligible", "biological_replicate", "technical_replicate"],
        ascending=[True, True, False, True, True],
        kind="stable",
    )
    series["replicate"] = series.groupby(["sample", "drug"], observed=True).cumcount().astype("int32")
    series["n_doses"] = series["n_doses"].astype("int16")

    for column in (*_PER_SERIES_STRINGS, *_PER_SERIES_NUMBERS):
        if column in frame.columns:
            series = series.merge(_single_values(frame, column), on=_GROUP, how="left")
        else:
            series[column] = np.nan if column in _PER_SERIES_NUMBERS else None
    for column in _PER_SERIES_NUMBERS:
        series[column] = series[column].astype("float64")
    for column in ("screen", "plate", "date", "assay"):
        series[column] = _as_missing(series[column])
    for column in metadata:
        series = series.merge(_metadata_values(frame, column), on=_GROUP, how="left")

    series = series.rename(columns={"sample": "native_sample", "drug": "native_drug"})
    series["native_sample"] = series["native_sample"].astype(str)
    series["native_drug"] = series["native_drug"].astype(str)
    columns = [*SERIES_COLUMNS, *(column.lower() for column in metadata)]
    return series[columns].reset_index(drop=True)


def _as_missing(values: pd.Series) -> pd.Series:
    """Return a string column as plain objects, with ``""`` and missing entries as ``None``."""
    objects = values.astype(object)
    return objects.where(objects.notna() & (objects != ""), None)


def _single_values(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Reduce *column* to its one value per series, ignoring missing wells.

    :param frame: The wells, with the :data:`_GROUP` columns.
    :param column: A per-series column.
    :returns: Frame of the :data:`_GROUP` columns and *column*, one row per series that has a value.
    :raises InvalidInputError: If a series has several distinct values, naming up to five of them.
    """
    distinct = frame[[*_GROUP, column]].dropna(subset=[column]).drop_duplicates()
    several = distinct.duplicated(_GROUP, keep=False)
    if several.any():
        offenders = _str_keys(distinct.loc[several, _GROUP].drop_duplicates())
        listed = [
            f"(sample={row.sample!r}, drug={row.drug!r}, culture={row.culture!r}, series key={row.series_key!r})"
            for row in offenders.head(5).itertuples(index=False)
        ]
        raise InvalidInputError(
            f"Column {column!r} varies within {len(offenders)} series; it must hold one value per series. "
            f"First: {', '.join(listed)}"
        )
    return _str_keys(distinct)


def _metadata_values(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Collect the distinct values of metadata *column* per series, ``;``-joined when there are several.

    The join runs on plain arrays rather than a per-group ``agg``: a column that differs in
    every well (a well ID) over millions of series would otherwise take hours.
    """
    source = f"meta:{column}"
    distinct = frame[[*_GROUP, source]].dropna(subset=[source]).drop_duplicates()
    if distinct.empty:
        return _str_keys(distinct[_GROUP]).assign(**{column.lower(): pd.Series(dtype=object)})
    ids = distinct.groupby(_GROUP, observed=True, sort=False).ngroup().to_numpy()
    codes = distinct[source].cat.codes.to_numpy()
    # Categories are sorted strings, so ordering by (series, code) sorts each series' values.
    order = np.lexsort((codes, ids))
    ids = ids[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    rendered = np.asarray(distinct[source].cat.categories, dtype=object)[codes[order]]
    joined = rendered[starts]
    several = np.flatnonzero(ends - starts > 1)
    if len(several):
        listed = rendered.tolist()
        joined[several] = [
            _VALUE_SEPARATOR.join(listed[a:b]) for a, b in zip(starts[several], ends[several], strict=True)
        ]
    values = distinct[_GROUP].iloc[order[starts]].reset_index(drop=True)
    values[column.lower()] = pd.Series(joined, dtype=object)
    return _str_keys(values)


def validate_columns(df: pd.DataFrame, metadata: Sequence[str]) -> None:
    """Reject a table curate cannot read before any work happens.

    :param df: The well-level input table.
    :param metadata: The requested metadata columns.
    :raises InvalidInputError: If a required or metadata column is missing, a column is neither
        known nor metadata, or two metadata columns would get the same name.
    """
    missing = [column for column in [*REQUIRED_COLUMNS, *metadata] if column not in df.columns]
    if missing:
        raise InvalidInputError(f"Missing column(s): {missing}")
    known = {*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS}
    reserved = {*SERIES_COLUMNS, *HIERARCHY_COLUMNS, *CONDITION_COLUMNS, *RANGE_COLUMNS}
    clashing = [column for column in metadata if column in known or column.lower() in reserved]
    if clashing:
        raise InvalidInputError(f"Metadata column(s) {clashing} clash with the columns curate reads or writes.")
    lowered = [column.lower() for column in metadata]
    if len(set(lowered)) != len(lowered):
        raise InvalidInputError(f"Metadata columns {list(metadata)} are not distinct once lowercased.")
    unexpected = [column for column in df.columns if column not in known and column not in metadata]
    if unexpected:
        renamed = " The 'experiment' column was renamed to 'culture'." if "experiment" in unexpected else ""
        raise InvalidInputError(
            f"Unexpected column(s) {unexpected}; curate reads {sorted(known)}. Pass the ones to keep per series "
            f"as metadata=..., or drop them.{renamed}"
        )
