"""Table helpers for :func:`drevalpy.data.concat`: prefixed IDs, ``obs`` stacking, drug ``var`` union."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.errors import InvalidInputError
from drevalpy.types.data.views import SMILES_COLUMN, STUDY_SEPARATOR

if TYPE_CHECKING:
    import pandas as pd

_MAX_LISTED = 8


def prefixed(study: str, ids: pd.Index) -> pd.Index:
    """Prefix every ID with ``<study>::``, keeping the index name."""
    import pandas as pd

    return pd.Index([f"{study}{STUDY_SEPARATOR}{item}" for item in ids], name=ids.name)


def listed(items: Sequence[object]) -> str:
    """Comma-join the first few *items*, saying how many more there are."""
    shown = ", ".join(str(item) for item in items[:_MAX_LISTED])
    extra = len(items) - _MAX_LISTED
    return f"{shown} and {extra} more" if extra > 0 else shown


def _tidy(column: pd.Series, inputs: Sequence[pd.Series]) -> pd.Series:
    """Give a stacked column back the dtype its *inputs* shared, where NaN filling changed it.

    Categoricals come back over the union of the input categories in first-seen order, a float dtype
    that every input had comes back as it was, and an ``object`` column of booleans becomes ``boolean``.
    """
    import pandas as pd

    dtypes = [item.dtype for item in inputs]
    if all(isinstance(dtype, pd.CategoricalDtype) for dtype in dtypes):
        categories = list(dict.fromkeys(item for dtype in dtypes for item in dtype.categories))
        return pd.Series(pd.Categorical(column.astype(object), categories=categories), index=column.index)
    first = dtypes[0]
    if all(dtype == first for dtype in dtypes) and column.dtype != first and first.kind == "f":
        return column.astype(first)
    if column.dtype != object:
        return column
    column = column.infer_objects()
    if column.dtype == object and column.dropna().map(lambda value: isinstance(value, (bool, np.bool_))).all():
        return column.astype("boolean")
    return column


def _present(frames: Sequence[pd.DataFrame], column: str) -> list[pd.Series]:
    """Return the *column* of each frame that has it."""
    return [frame[column] for frame in frames if column in frame.columns]


def stack_obs(frames: Sequence[pd.DataFrame], *, ignore_index: bool = False) -> pd.DataFrame:
    """Stack ``obs`` tables row-wise; a column missing in one table is NaN there.

    :param frames: Tables whose indexes are already unique across tables, unless *ignore_index*.
    :param ignore_index: Number the rows ``0..n-1`` instead of keeping the indexes.
    :returns: A new table with the union of the columns in first-seen order, keeping the
        dtypes the tables shared (see :func:`_tidy`).
    """
    import pandas as pd

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        stacked = pd.concat(list(frames), join="outer", ignore_index=ignore_index)
    for column in stacked.columns:
        stacked[column] = _tidy(stacked[column], _present(frames, column))
    return stacked


def _check_smiles(frames: Sequence[pd.DataFrame]) -> None:
    """Raise if one drug ID carries two different ``canonical_smiles``."""
    import pandas as pd

    with_smiles = [frame[SMILES_COLUMN].astype(object) for frame in frames if SMILES_COLUMN in frame.columns]
    if len(with_smiles) < 2:
        return
    counts = pd.concat(with_smiles).dropna().groupby(level=0).nunique()
    conflicting = list(counts.index[counts > 1])
    if conflicting:
        raise InvalidInputError(
            f"{SMILES_COLUMN} differs between datasets for {len(conflicting)} drug IDs: {listed(conflicting)}. "
            "One drug ID needs one structure; use curated files that share it."
        )


def union_var(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Union the drug tables of several inputs.

    Raises ``InvalidInputError`` if a drug has different ``canonical_smiles`` in different inputs.

    :param frames: One drug ``var`` table per input, indexed by drug ID.
    :returns: A table over the drug IDs in first-seen order. For each drug and column, the
        first non-null value wins.
    """
    import pandas as pd

    _check_smiles(frames)
    ids = pd.Index([item for frame in frames for item in frame.index]).unique()
    ids.name = frames[0].index.name
    columns = list(dict.fromkeys(column for frame in frames for column in frame.columns))
    merged = pd.DataFrame(index=ids)
    for column in columns:
        values = pd.Series(np.nan, index=ids, dtype=object)
        for frame in frames:
            if column in frame.columns:
                values = values.where(values.notna(), frame[column].astype(object).reindex(ids))
        merged[column] = _tidy(values, _present(frames, column))
    return merged
