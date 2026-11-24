"""Turn the dataset argument of every entry point (names, paths, datasets, or several of them) into one dataset.

:data:`DatasetLike` is the type of that argument and :func:`resolve_dataset` the one function that reads it;
``run``, ``experiment``, ``predict``, ``final_model``, ``split``, ``randomization`` and the command line all go
through it, so each accepts the same forms.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from upath import UPath

from drevalpy.errors import InvalidInputError
from drevalpy.types.data.dataset import Dataset

from ._concat import concat
from .datasets._load import load

_One = Dataset | str | os.PathLike[str] | UPath

#: A dataset, the registered name or ``.h5mu`` path (``str``, ``Path`` or ``UPath``) of one, or a sequence of them
#: to concatenate into one cross-study dataset.
DatasetLike = _One | Sequence[_One]


def resolve_dataset(dataset: DatasetLike) -> Dataset:
    """Load names and paths with :func:`~drevalpy.data.load`, and concatenate several datasets into one.

    :param dataset: A dataset, a registered name or ``.h5mu`` path, or a sequence of them.
    :returns: The dataset; for a sequence of two or more, their :func:`~drevalpy.data.concat`.
    :raises InvalidInputError: If *dataset* is an empty sequence.
    """
    items = list(dataset) if isinstance(dataset, Sequence) and not isinstance(dataset, str) else [dataset]
    if not items:
        raise InvalidInputError("dataset must not be an empty sequence")
    datasets = [load(item) if isinstance(item, (str, os.PathLike, UPath)) else item for item in items]
    return datasets[0] if len(datasets) == 1 else concat(datasets)
