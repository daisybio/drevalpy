"""``ModelConfig`` and its builders ``from_dict``, ``from_recipe`` and ``from_yaml``.

A config is legal when each side has a featurizer exactly when the predictor reads that side
(:func:`~drevalpy.components.predictors.inputs.predictor_inputs`), and the featurizer emits what
it reads. A single-drug predictor routes pairs by drug, so it needs no drug featurizer. The
builders raise every validation error as one ``ValueError`` of ``location: message`` parts.
"""

from __future__ import annotations

from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator, model_validator
from upath import UPath as Path

from drevalpy.components.predictors.inputs import InputKind, Inputs, predictor_inputs
from drevalpy.models.config._parse import format_model_recipe, parse_model_recipe
from drevalpy.models.config.featurizer import FeaturizerConfig
from drevalpy.models.config.predictor import PredictorConfig
from drevalpy.models.hyperparameters import PREDICTOR_SLOT, key
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import Side
from drevalpy.types.enums import ModelScope, PredictionMode


class ModelConfig(BaseModel):
    """Which featurizers and predictor a model is composed of, and their search spaces.

    Concrete hyperparameter values live on :class:`~drevalpy.models.spec.ModelSpec`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_featurizer: FeaturizerConfig | None = None
    drug_featurizer: FeaturizerConfig | None = None
    predictor: PredictorConfig
    prediction_mode: PredictionMode = PredictionMode.REGRESSION

    @field_validator("sample_featurizer", "drug_featurizer", mode="before")
    @classmethod
    def _parse_slot(cls, value: object, info: ValidationInfo) -> object:
        """Read a featurizer slot for its side, so errors are reported under the slot's name.

        :param value: The slot's featurizer config in any accepted spelling, or ``None``.
        :param info: Validation info naming the slot.
        :returns: The slot validated for its side.
        """
        side = Side.SAMPLE if info.field_name == "sample_featurizer" else Side.DRUG
        return None if value is None else FeaturizerConfig.parse(value, side)

    @model_validator(mode="after")
    def _check_predictor(self) -> ModelConfig:
        """Check the prediction mode, and each side's featurizer against what the predictor reads.

        :returns: This config, unchanged.
        :raises ValueError: If the predictor does not support the mode, or a side has a featurizer it does not
            read or lacks one it reads. Unknown predictor names raise from the registry.
        """
        name = self.predictor.name
        cls = self.predictor.predictor_class
        if self.prediction_mode not in cls.supported_modes:
            raise ValueError(
                f"Predictor {name!r} does not support prediction_mode={self.prediction_mode!r}; "
                f"supported_modes={sorted(cls.supported_modes)}"
            )
        featurizers = self.featurizers()
        for side in Side:
            featurizer, inputs = featurizers.get(side), predictor_inputs(cls, side)
            if inputs.kind is InputKind.NONE:
                if featurizer is not None:
                    raise ValueError(f"Predictor {name!r} reads no {side} features and forbids a {side}_featurizer")
            elif featurizer is not None:
                _check_inputs(name, side, inputs, featurizer)
            elif not (side is Side.DRUG and cls.scope is ModelScope.SINGLE_DRUG):
                raise ValueError(f"Predictor {name!r} requires a {side}_featurizer")
        return self

    @property
    def scope(self) -> ModelScope:
        """Whether the model trains one predictor per drug or one across all drugs, as its predictor declares."""
        return self.predictor.predictor_class.scope

    @property
    def recipe(self) -> str | None:
        """The recipe ``from_recipe`` reads back into the same components.

        It is ``None`` for a model with a drug featurizer and no sample featurizer.

        Options and search spaces are not part of a recipe.
        """
        if self.sample_featurizer is None and self.drug_featurizer is not None:
            return None
        sample, drug = self.featurizer_recipes
        return format_model_recipe(sample, drug, self.predictor.name)

    @property
    def hyperparameter_space(self) -> dict[str, Any]:
        """The search spaces of all components under their qualified keys.

        The order is the sample featurizer leaves, the drug featurizer leaves, then the predictor. A component's
        space is its config's ``effective_space``: the one the config declares, else its class's.
        """
        merged: dict[str, Any] = {}
        for side, root in self.featurizers().items():
            for leaf in root.leaves():
                merged.update(
                    {
                        key(f"{side}_featurizer", leaf.selector, name): entry
                        for name, entry in leaf.effective_space.items()
                    }
                )
        merged.update(
            {
                key(PREDICTOR_SLOT, self.predictor.name, name): entry
                for name, entry in self.predictor.effective_space.items()
            }
        )
        return merged

    @property
    def featurizer_recipes(self) -> tuple[str | None, str | None]:
        """The recipe slots of the sample and the drug featurizer, ``None`` for a side without one."""
        sample, drug = self.sample_featurizer, self.drug_featurizer
        return None if sample is None else sample.recipe, None if drug is None else drug.recipe

    def featurizers(self) -> dict[Side, FeaturizerConfig]:
        """Return the featurizer slots that are set, by side, sample first.

        :returns: Side to its featurizer config; a side without a featurizer is absent.
        """
        slots = {Side.SAMPLE: self.sample_featurizer, Side.DRUG: self.drug_featurizer}
        return {side: root for side, root in slots.items() if root is not None}


def _describe(blocks: dict[str, FeatureFormat]) -> str:
    """List block names, adding the format of each block that is not a numeric matrix."""
    return ", ".join(
        name if fmt == FeatureFormat.NUMERIC_MATRIX else f"{name}:{fmt.value}" for name, fmt in blocks.items()
    )


def _check_inputs(predictor: str, side: Side, inputs: Inputs, featurizer: FeaturizerConfig) -> None:
    """Check that *featurizer* emits what *inputs* reads.

    :param predictor: Predictor name, for the message.
    :param side: Side of *featurizer*.
    :param inputs: The predictor's declaration for *side*.
    :param featurizer: The side's featurizer config.
    :raises ValueError: If a required block is missing, or a matrix input gets a non-numeric block.
    """
    emitted = featurizer.output_blocks()
    if inputs.kind is InputKind.MATRIX:
        if any(fmt != FeatureFormat.NUMERIC_MATRIX for fmt in emitted.values()):
            raise ValueError(
                f"Predictor {predictor!r} reads one {FeatureFormat.NUMERIC_MATRIX.value} design matrix from the "
                f"{side} featurizer {featurizer.name!r}, which emits [{_describe(emitted)}]"
            )
        return
    missing = [spec for spec in inputs.specs if isinstance(spec, str) and spec not in emitted]
    if missing:
        raise ValueError(
            f"Predictor {predictor!r} needs {side} block(s) {missing} "
            f"but the {side} featurizer {featurizer.name!r} emits [{_describe(emitted)}]"
        )
    for alternatives in inputs.specs:
        if isinstance(alternatives, tuple) and not emitted.keys() & set(alternatives):
            raise ValueError(
                f"Predictor {predictor!r} needs one of the {side} blocks [{', '.join(alternatives)}] but the {side} "
                f"featurizer {featurizer.name!r} emits [{_describe(emitted)}]"
            )


def _validated(data: dict[str, Any], prefix: str) -> ModelConfig:
    """Validate *data* as a model config, raising its errors as one ``ValueError`` that starts with *prefix*.

    :param data: Mapping with featurizer and predictor sections.
    :param prefix: What the message starts with.
    :returns: Validated ``ModelConfig``.
    :raises ValueError: If validation fails; pydantic's ``Value error, `` prefix is dropped.
    """
    try:
        return ModelConfig.model_validate(data)
    except ValidationError as exc:
        entries = []
        for error in exc.errors():
            message = str(error["ctx"]["error"]) if error["type"] == "value_error" else str(error["msg"])
            location = " -> ".join(str(part) for part in error["loc"])
            entries.append(f"{location}: {message}" if location else message)
        raise ValueError(prefix + "; ".join(entries)) from exc


def from_dict(data: dict[str, Any], *, source: Path | str | None = None) -> ModelConfig:
    """Build a ``ModelConfig`` from a plain mapping, such as a parsed YAML file.

    :param data: Mapping with featurizer and predictor sections.
    :param source: Optional path or label included in error messages.
    :returns: Validated ``ModelConfig``; an invalid *data* raises ``ValueError``.
    """
    where = "" if source is None else f" in {source}"
    return _validated(data, f"Invalid model config{where}: ")


def from_recipe(recipe: str) -> ModelConfig:
    """Build a ``ModelConfig`` from a recipe; zoo names are read by ``ModelSpec.from_name``.

    :param recipe: A recipe of one to three colon-separated parts, such as
        ``"pca[gene_expression]:fingerprints:elasticNet"``.
    :returns: Validated ``ModelConfig``; an invalid *recipe* raises ``ValueError`` saying why, without
        repeating the recipe.
    """
    return _validated(parse_model_recipe(recipe), "")


def read_yaml_mapping(path: Path | str, what: str) -> dict[str, Any]:
    """Read a YAML file whose top-level node is a mapping.

    :param path: YAML file.
    :param what: What the file holds, for the messages (``"Model config YAML"``).
    :returns: The parsed mapping.
    :raises FileNotFoundError: If ``path`` does not exist.
    :raises TypeError: If the YAML top-level node is not a mapping.
    """
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"{what} not found: {yaml_path}")
    with yaml_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{what} must contain a mapping: {yaml_path}")
    return data


def from_yaml(path: Path | str) -> ModelConfig:
    """Load a ``ModelConfig`` from a YAML file.

    :param path: Path to a YAML mapping describing the model config.
    :returns: Validated ``ModelConfig``; :func:`read_yaml_mapping` and :func:`from_dict` raise for a
        missing, non-mapping or invalid file.
    """
    return from_dict(read_yaml_mapping(path, "Model config YAML"), source=Path(path))
