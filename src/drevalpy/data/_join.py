"""How :func:`drevalpy.data.concat` combines views that disagree on feature names."""

from __future__ import annotations

from enum import StrEnum


class Join(StrEnum):
    """Values of ``join``: how views that disagree on feature names are combined."""

    EXACT = "exact"
    INNER = "inner"
