"""A small ``response.uns["replicate_fits"]`` table in the format the curation pipeline writes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from drevalpy.curation._curvecurator import Status
from drevalpy.curation._replicate_fits import _FLOAT_COLUMNS, ID_COLUMNS, METRICS, to_schema
from drevalpy.data import _replicate_fits

#: Columns with a value that is not the generic ``<column>-<i % 3>`` text.
_INTEGER_COLUMNS = ("replicate", "biological_replicate", "technical_replicate")


def fits_table(samples: Sequence[str], drugs: Sequence[str], *, extra: str | None = None) -> pd.DataFrame:
    """Two replicate rows for every (sample, drug) pair, in the schema curation writes.

    The columns are those of :data:`drevalpy.curation._replicate_fits.ID_COLUMNS` and
    :data:`~drevalpy.curation._replicate_fits.METRICS`, so the table follows the curation schema;
    :func:`~drevalpy.curation._replicate_fits.to_schema` sets the dtypes.

    :param samples: Canonical sample IDs.
    :param drugs: Canonical drug IDs.
    :param extra: Name of an optional dataset-specific categorical column.
    :returns: The table, with a ``RangeIndex``.
    """
    pairs = [(sample, drug) for sample in samples for drug in drugs for _ in range(2)]
    n_rows = len(pairs)
    replicate = np.tile(np.array([1, 2]), n_rows // 2)
    values = {
        _replicate_fits.SAMPLE_COLUMN: [sample for sample, _ in pairs],
        "pubchem_id": [drug for _, drug in pairs],
        "native_sample": [sample for sample, _ in pairs],
        "native_drug": [drug for _, drug in pairs],
        "replicate": replicate,
        "n_doses": np.full(n_rows, 9),
        "source": ["replicate"] * n_rows,
        "status": ["fitted"] * n_rows,
        "in_pooled_fit": [False] * n_rows,
    }
    values.update({column: replicate for column in _INTEGER_COLUMNS})
    values.update({column: np.full(n_rows, 25.0) for column in _FLOAT_COLUMNS})
    table = pd.DataFrame(
        {column: values.get(column, [f"{column}-{i % 3}" for i in range(n_rows)]) for column in ID_COLUMNS}
    )
    for metric in METRICS:
        table[metric] = np.linspace(0, 1, n_rows, dtype=np.float32)
    table["ic50_range"] = 0.0  # the code of "within"
    table["pEC50"] = np.linspace(5, 7, n_rows, dtype=np.float32)
    if extra is not None:
        table[extra] = [f"{extra}-{i % 3}" for i in range(n_rows)]
    table = to_schema(table)
    table["status"] = table["status"].cat.set_categories([status.value for status in Status])
    return table
