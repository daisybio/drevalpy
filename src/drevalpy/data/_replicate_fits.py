"""The per-replicate curve fits stored in ``response.uns["replicate_fits"]``.

The curation pipeline writes one row per replicate concentration series of a (sample, drug)
pair: the canonical IDs in :data:`SAMPLE_COLUMN` and ``pubchem_id``, the fit
status and metrics, and dataset-specific metadata. Text columns are categoricals.
This module is the one place that knows that format; :func:`drevalpy.data.concat`
goes through it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ._concat_tables import prefixed, stack_obs

if TYPE_CHECKING:
    import pandas as pd

#: Key of the table in the ``uns`` of a response-shaped modality.
KEY = "replicate_fits"
#: Column holding the canonical sample ID (a ``response.obs_names`` entry).
SAMPLE_COLUMN = "sample_id"


def _with_prefixed_samples(table: pd.DataFrame, study: str) -> pd.DataFrame:
    """Copy of *table* with ``<study>::`` before each sample ID, keeping a categorical dtype."""
    import pandas as pd

    out = table.reset_index(drop=True)
    column = out[SAMPLE_COLUMN]
    ids = prefixed(study, pd.Index(column.astype(object)))
    if isinstance(column.dtype, pd.CategoricalDtype):
        out[SAMPLE_COLUMN] = pd.Categorical(ids)
    else:
        out[SAMPLE_COLUMN] = ids.to_numpy()
    return out


def stack(tables: Sequence[pd.DataFrame | None], names: Sequence[str]) -> pd.DataFrame | None:
    """Stack the replicate-fits tables of several inputs, as :func:`drevalpy.data.concat` stacks rows.

    :param tables: The table of each input, or ``None`` where an input has none.
    :param names: Dataset name of each input; it prefixes the sample IDs as ``<study>::<sample_id>``.
    :returns: One table with the union of the columns in first-seen order, ``NaN`` where an
        input lacks a column, and categoricals over the union of the categories; ``None`` if
        any input has no table.
    """
    if any(table is None for table in tables):
        return None
    frames = [
        _with_prefixed_samples(table, name) for table, name in zip(tables, names, strict=True) if table is not None
    ]
    return stack_obs(frames, ignore_index=True)
