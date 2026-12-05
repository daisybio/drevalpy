"""The structural type every response transformation satisfies."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Any, NoReturn, Protocol, runtime_checkable

from drevalpy.errors import InvalidInputError


class GroupLevel(StrEnum):
    """What a group-aware transformer groups the pairs by: the label column the model pipeline builds for it."""

    DRUG = "drug"
    TISSUE = "tissue"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown level with the list of known ones.

        :param value: The level that matched no member.
        :raises InvalidInputError: Always.
        """
        raise InvalidInputError(f"Unknown group level {value!r}; choose from {', '.join(repr(level) for level in cls)}")


@runtime_checkable
class ResponseTransformer(Protocol):
    """An unfitted or fitted response transformation, such as a sklearn scaler or ``GroupMeanCenterer``.

    The members are loosely typed because sklearn's scalers and ``GroupMeanCenterer`` take different
    arguments. ``get_params`` and ``set_params`` are what ``sklearn.base.clone`` needs. A transformer
    that needs group labels also sets ``requires_groups = True`` and names its group ``levels``.
    """

    fit: Callable[..., Any]
    transform: Callable[..., Any]
    inverse_transform: Callable[..., Any]
    get_params: Callable[..., Any]
    set_params: Callable[..., Any]
