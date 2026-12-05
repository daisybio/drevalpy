"""The pickle round trip the tests use to check that a fitted object keeps its state."""

from __future__ import annotations

import pickle
from typing import TypeVar

_T = TypeVar("_T")


def pickle_round_trip(obj: _T) -> _T:
    """Return *obj* pickled and loaded again, the way a fitted component is persisted.

    :param obj: Object to round-trip.
    :returns: The loaded copy.
    """
    return pickle.loads(pickle.dumps(obj))  # noqa: S301 -- pickled in the same expression
