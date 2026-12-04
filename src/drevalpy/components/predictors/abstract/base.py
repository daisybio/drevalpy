"""Base class for predictors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from drevalpy.components._nan_threshold import warn_if_above_nan_threshold
from drevalpy.components.hyperparameter_space import TunableComponent
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.errors import NotFittedError
from drevalpy.types.enums import Accelerator, ModelScope, PredictionMode

if TYPE_CHECKING:
    from drevalpy.types.data.predictor_input import PredictorInput


def _as_default_type(value: Any, spec: dict[str, Any] | None) -> Any:
    """Return *value* as an ``int`` or ``float`` when the entry's default is one, so a string from a config file works.

    :param value: A hyperparameter value.
    :param spec: Its search-space entry, or ``None`` for a name outside the space.
    :returns: *value* converted to the type of ``spec["default"]`` if that is ``int`` or ``float``; else *value*.
    """
    if spec is None or value is None:
        return value
    default_type = type(spec["default"])
    return default_type(value) if default_type in (int, float) else value


class Predictor(TunableComponent, ABC):
    """Train and predict drug response from a ``PredictorInput``.

    Predictors take featurizer outputs and predict a response for each drug/sample pair in *data*.
    Subclasses must be registered to the predictor registry using ``@register``,
    so that they can be discovered and used in models.

    ``sample_inputs`` and ``drug_inputs`` declare what each side's featurizer must emit
    (see :mod:`drevalpy.components.predictors.inputs`). A fitted predictor is persisted by
    pickling it, so fitted state lives in ordinary attributes.

    ``fit`` and ``predict`` check what a subclass need not: ``predict`` before ``fit`` raises
    :class:`~drevalpy.errors.NotFittedError`, and ``data.stopping`` is ``None`` unless at least one
    early-stopping pair has features and a response (always set for a predictor that sets
    ``requires_early_stopping``). A predictor reads its hyperparameters as the type of their declared default:
    ``self._hyperparameters["epochs"]`` is already an ``int`` for an ``int`` default.

    Early stopping costs pairs: for a model that stops early, the run cuts whole groups out of the
    validation set as the stopping holdout, so tuning scores fewer pairs, and a predictor declares
    whether it needs that. One that does not stop early (any scikit-learn one) sets neither flag
    and keeps every validation pair for tuning. ``supports_early_stopping`` marks one that stops
    early when it gets a holdout and trains its full epoch budget when none is usable.
    ``requires_early_stopping`` marks one whose training loop picks its weights by the stopping
    loss and has no fixed-budget path, so ``fit`` raises without a usable stopping pair.
    :attr:`~drevalpy.models.ModelSpec.early_stopping` combines these with the featurizers'
    ``requires_early_stopping`` into the model's level.
    """

    sample_inputs: ClassVar[Inputs]
    drug_inputs: ClassVar[Inputs]
    #: Whether the fit stops early on ``data.stopping`` when there is one, and trains its full budget
    #: without. A predictor that requires early stopping uses it by definition and leaves this unset.
    supports_early_stopping: ClassVar[bool] = False
    #: Whether ``fit`` raises unless ``data.stopping`` holds a usable pair.
    requires_early_stopping: ClassVar[bool] = False
    supported_modes: ClassVar[frozenset[PredictionMode]] = frozenset({PredictionMode.REGRESSION})
    scope: ClassVar[ModelScope] = ModelScope.MULTI_DRUG
    nan_threshold: ClassVar[float] = 0.2
    #: Response layers of the dataset (such as ``regulation``) the fit reads from
    #: ``data.response_layers``, beside the response it trains on. Training only; a layer the
    #: dataset lacks is left out of the input, so the predictor must cope without it.
    response_layers: ClassVar[tuple[str, ...]] = ()
    #: Whether it uses a torch accelerator, set by ``register(accelerator=...)``.
    accelerator: ClassVar[Accelerator] = Accelerator.NONE
    #: SPDX license of the ported code, set by ``register(license=...)``; ``None`` means the package's.
    license: ClassVar[str | None] = None
    #: SPDX license of the downloaded third-party files, set by ``register(artifact_license=...)``.
    artifact_license: ClassVar[str | None] = None
    _fitted: bool = False

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Store hyperparameters merged with class defaults, each ``int`` or ``float`` one as its default's type.

        :param hyperparameters: Optional overrides applied on top of the defaults from
            ``default_hyperparameters``; a value outside the hyperparameter space is kept as given.
        """
        space = self.get_hyperparameter_space()
        values = {**self.default_hyperparameters(), **(hyperparameters or {})}
        self._hyperparameters: dict[str, Any] = {
            name: _as_default_type(value, space.get(name)) for name, value in values.items()
        }

    def fit(self, data: PredictorInput) -> None:
        """Validate the input, filter NaN pairs, and delegate to ``_fit``.

        :param data: Featurized sample/drug pairs with training responses.
        :raises ValueError: If *data* has pairs but none of them has a response.
        """
        if len(data) and np.isnan(data.response).all():
            raise ValueError("Predictors require response values during fit")
        valid_mask = self._valid_pair_mask(data)
        valid_mask &= ~np.isnan(data.response)
        warn_if_above_nan_threshold(self, valid_mask, "fit")
        if not valid_mask.all():
            data = data[valid_mask]
        self._fit(self._filter_early_stopping(data))
        self._fitted = True

    def _filter_early_stopping(self, data: PredictorInput) -> PredictorInput:
        """Remove unusable stopping pairs and enforce the predictor requirement.

        :param data: Training input, possibly carrying early-stopping pairs.
        :returns: *data* with early-stopping pairs restricted to pairs with valid features and response,
            and no early stopping at all when none remains.
        :raises ValueError: If the predictor requires early stopping and no usable pair remains.
        """
        stopping = data.stopping
        if stopping is not None:
            keep = self._valid_pair_mask(stopping) & ~np.isnan(stopping.response)
            stopping = stopping[keep] if keep.any() else None
        if self.requires_early_stopping and stopping is None:
            raise ValueError(f"{type(self).__name__} requires a usable early-stopping holdout")
        return replace(data, stopping=stopping)

    @abstractmethod
    def _fit(self, data: PredictorInput) -> None:
        """Subclass fitting logic (at least one pair has a response).

        :param data: Featurized sample/drug pairs with training responses.
        """

    def predict(self, data: PredictorInput) -> np.ndarray:
        """Predict response, returning NaN for pairs with NaN features.

        :param data: Featurized sample/drug pairs to score.

        :returns: One predicted response per pair in *data*.
        :raises NotFittedError: If ``fit`` has not completed on this predictor.
        """
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__} must be fitted before it predicts")
        valid_mask = self._valid_pair_mask(data)
        if valid_mask.all():
            return self._predict(data)
        result = np.full(len(data), np.nan, dtype=np.float64)
        if valid_mask.any():
            result[valid_mask] = self._predict(data[valid_mask])
        return result

    @abstractmethod
    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Subclass prediction logic on pre-validated (non-NaN) pairs.

        :param data: Featurized sample/drug pairs to score.

        :returns: One predicted response per pair in *data*.
        """

    # ------------------------------------------------------------------
    # NaN detection helpers
    # ------------------------------------------------------------------

    def _valid_pair_mask(self, data: PredictorInput) -> np.ndarray:
        """Return boolean mask over pairs where features are non-NaN.

        Each entity row is checked once and the result is indexed to the pairs, so no pair-level copy of an
        entity feature matrix is made.

        :param data: Model input.
        :returns: Boolean array of shape ``(len(data),)``.
        """
        valid = np.ones(len(data), dtype=bool)
        if len(data) == 0:
            return valid
        for table, indices in ((data.sample, data.sample_pair_idx), (data.drug, data.drug_pair_idx)):
            if table is None or indices is None:
                continue
            for block in table.blocks.values():
                if block.entity_aligned:
                    valid &= self._valid_feature_rows(block.values)[indices]
        return valid

    @staticmethod
    def _valid_feature_rows(rows: np.ndarray) -> np.ndarray:
        """Identify numeric NaNs and object placeholders across trailing dimensions.

        :param rows: Feature rows, one per pair.
        :returns: Boolean array, ``True`` for rows without NaN or ``None`` entries.
        """
        if rows.dtype.kind in "biufc":
            return ~np.isnan(rows).reshape(len(rows), -1).any(axis=1)
        if rows.dtype == object:
            return np.array([all(item is not None for item in row.flat) for row in rows.reshape(len(rows), -1)])
        return np.ones(len(rows), dtype=bool)

    def is_fitted(self) -> bool:
        """Return whether ``fit`` has completed on this predictor.

        :returns: ``True`` after a successful ``fit``.
        """
        return self._fitted
