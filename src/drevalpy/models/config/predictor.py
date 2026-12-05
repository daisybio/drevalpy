"""``PredictorConfig``: the predictor of a model and the search space it is tuned over."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, model_validator

from drevalpy.components.hyperparameter_space import effective_space, validate_hyperparameter_space
from drevalpy.models.config._parse import DEFAULTS, component_fields, fold_defaults
from drevalpy.models.config.immutable import FrozenMapping, thaw_value
from drevalpy.registry.predictor import predictor_registry

if TYPE_CHECKING:
    from drevalpy.components.predictors.abstract.base import Predictor


class PredictorConfig(BaseModel):
    """A registered predictor by ``name``, and the ``hyperparameter_space`` that replaces its own.

    Reads a bare name, or a mapping that may also carry ``defaults``. The config is deeply frozen.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    hyperparameter_space: FrozenMapping | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: object) -> object:
        """Read a bare name, and fold ``defaults`` into the search space.

        :param data: A predictor name, a mapping of fields or a config.
        :returns: Canonical field mapping, or *data* unchanged if it is a config.
        """
        if isinstance(data, PredictorConfig):
            return data
        if isinstance(data, str):
            return {"name": data}
        fields = component_fields(
            data, cls, "predictor", "hyperparameters go under 'defaults' or 'hyperparameter_space'"
        )
        if DEFAULTS in fields:
            fold_defaults(fields, predictor_registry.get(fields["name"]), f"predictor {fields['name']!r}")
        return fields

    @model_validator(mode="after")
    def _check_space(self) -> PredictorConfig:
        """Check the declared search space.

        :returns: This config, unchanged.
        """
        validate_hyperparameter_space(
            self.hyperparameter_space, context=f"PredictorConfig({self.name!r}).hyperparameter_space"
        )
        return self

    @property
    def predictor_class(self) -> type[Predictor]:
        """The registered predictor class this config names."""
        return predictor_registry.get(self.name)

    @property
    def effective_space(self) -> dict[str, Any]:
        """The search space this predictor is tuned over: its declared ``hyperparameter_space``, else its class's."""
        return effective_space(self.hyperparameter_space, self.predictor_class)

    def create_instance(self, hyperparameters: Mapping[str, Any] | None = None) -> Predictor:
        """Build the registered predictor.

        :param hyperparameters: Concrete constructor values for this predictor.
        :returns: Predictor instance for this config.
        """
        return self.predictor_class(hyperparameters=thaw_value(hyperparameters or {}))
