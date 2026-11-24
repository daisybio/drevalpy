"""Pick a response transformation by its pipeline option name."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from drevalpy.errors import UnknownNameError

if TYPE_CHECKING:
    from ._protocol import ResponseTransformer


class ResponseTransformation(StrEnum):
    """The names ``get_response_transformation`` accepts, as the CLI option ``--response-transformation`` lists them."""

    NONE = "none"
    STANDARD = "standard"
    MINMAX = "minmax"
    ROBUST = "robust"
    DRUG_MEAN = "drug_mean"
    DRUG_TISSUE_MEAN = "drug_tissue_mean"


def get_response_transformation(response_transformation: str | None) -> ResponseTransformer | None:
    """Return the response transformation for a pipeline option.

    ``"drug_mean"`` subtracts the per-drug mean of the training scope. ``"drug_tissue_mean"`` does the
    same per drug and tissue, falling back to the per-drug mean for a (drug, tissue) combination the
    training scope did not contain. Both add the mean back to the predictions.

    :param response_transformation: ``None`` or one of the :class:`ResponseTransformation` names, in any letter
        case; ``"none"`` means no transformation.
    :returns: A new, unfitted transformer, or ``None`` for no transformation.
    :raises UnknownNameError: If *response_transformation* is not recognized.
    """
    if response_transformation is None:
        return None
    try:
        name = ResponseTransformation(response_transformation.lower())
    except ValueError:
        choices = ", ".join(repr(choice.value) for choice in ResponseTransformation)
        raise UnknownNameError(
            f"Unknown response transformation {response_transformation}. Choose from {choices}"
        ) from None
    if name is ResponseTransformation.NONE:
        return None
    if name in (ResponseTransformation.DRUG_MEAN, ResponseTransformation.DRUG_TISSUE_MEAN):
        from ._group_mean import GroupMeanCenterer

        return GroupMeanCenterer(("drug",) if name is ResponseTransformation.DRUG_MEAN else ("drug", "tissue"))
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

    scalers = {
        ResponseTransformation.STANDARD: StandardScaler,
        ResponseTransformation.MINMAX: MinMaxScaler,
        ResponseTransformation.ROBUST: RobustScaler,
    }
    return scalers[name]()
