"""Reusable conformance checks for third-party featurizers and predictors.

Registration validates a component's declarations, not its behaviour: a class
missing ``transform`` registers happily and only fails when instantiated, and a
fitted attribute that does not pickle is invisible until a saved model is reloaded.
The checks below close that gap by actually running the component, and are what a
plugin's test suite parametrizes over.

Each ``check_*`` function raises :class:`ConformanceError` with a message naming
the component and the broken expectation, and otherwise returns ``None``.

Every check in a family takes the same arguments - ``(cls, fixture, **kwargs)``,
where the fixture is a dataset for featurizers and a :class:`~drevalpy.plugin.PredictorInput`
for predictors and may be omitted - so a suite can parametrize over :data:`FEATURIZER_CHECKS` or
:data:`PREDICTOR_CHECKS` directly::

    @pytest.mark.parametrize("check", FEATURIZER_CHECKS)
    def test_my_featurizer_conforms(check):
        check(MyFeaturizer)
"""

from __future__ import annotations

import io
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import InputKind, predictor_inputs
from drevalpy.data import synthetic
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.feature_format import FeatureFormat
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import ModelScope

from .inputs import build_synthetic_input


class ConformanceError(AssertionError):
    """Raised when a component does not honour the featurizer/predictor contract.

    Subclasses ``AssertionError`` so a failure reads as a test failure when
    raised from inside a test.
    """


def _require(condition: object, message: str) -> None:
    """Raise :class:`ConformanceError` with *message* unless *condition* holds."""
    if not condition:
        raise ConformanceError(message)


def _side(cls: type[Any]) -> Side:
    """Return the side the checks run *cls* on: the side it is registered on.

    :param cls: Registered featurizer class.
    :returns: Its ``side``; a :class:`ConformanceError` is raised if *cls* is not registered.
    """
    side = getattr(cls, "side", None)
    _require(side is not None, f"{cls.__name__} has no side; register it with register_featurizer(..., side=...)")
    return Side(side)


def _instantiate(cls: type[Any], base: type[Any], kwargs: Mapping[str, Any]) -> Any:
    """Construct *cls* with *kwargs* and require the result to be a *base*.

    :param cls: Component class to instantiate.
    :param base: The component base class the instance must derive from.
    :param kwargs: Constructor keyword arguments.
    :returns: The constructed instance.
    :raises ConformanceError: If construction raises ``TypeError`` or the result is not a *base*.
    """
    try:
        instance = cls(**kwargs)
    except TypeError as exc:
        msg = f"{cls.__name__} could not be constructed with {dict(kwargs)!r}: {exc}"
        raise ConformanceError(msg) from exc
    _require(isinstance(instance, base), f"{cls.__name__} is not a {base.__name__} subclass instance")
    return instance


def _joblib_round_trip(obj: Any, cls: type[Any]) -> Any:
    """Dump *obj* with joblib and load it back.

    :param obj: A fitted featurizer or predictor.
    :param cls: Its class, for the message.
    :returns: The loaded copy.
    :raises ConformanceError: If *obj* cannot be pickled.
    """
    import joblib

    buffer = io.BytesIO()
    try:
        joblib.dump(obj, buffer)
    except Exception as exc:
        raise ConformanceError(f"{cls.__name__} could not be pickled: {exc}") from exc
    buffer.seek(0)
    return joblib.load(buffer)


def feature_source_for(cls: type[Featurizer], dataset: Dataset) -> FeatureSource:
    """Return a feature source over every entity of a side the featurizer supports.

    :param cls: Registered featurizer class; its own side is used.
    :param dataset: Dataset to wrap.
    :returns: A source for that side.
    """
    side = _side(cls)
    return FeatureSource(dataset, side)


def _features(featurizer: Featurizer, source: FeatureSource, ids: np.ndarray, *, fit: bool) -> FeaturizerOutput:
    from drevalpy.models._feature_preparation import prepare_features

    return prepare_features(featurizer, source, ids, train_pair_ids=ids if fit else None)


def check_featurizer_instantiates(
    cls: type[Featurizer],
    dataset: Dataset | None = None,
    **kwargs: Any,
) -> Featurizer:
    r"""Check that *cls* can be constructed with its declared defaults.

    This is the check registration cannot make: ``ABCMeta`` only enforces
    abstract methods at instantiation, so a featurizer missing ``fit`` or
    ``transform`` registers cleanly and fails here.

    :param cls: Featurizer class to instantiate.
    :param dataset: Unused; accepted so every entry of :data:`FEATURIZER_CHECKS`
        takes the same arguments and a suite can parametrize over the tuple.
    :param \*\*kwargs: Constructor keyword arguments. Defaults to none, i.e. the
        featurizer must be constructible with no arguments.
    :returns: The constructed instance; a failed construction, or a result that is not a
        :class:`~drevalpy.components.featurizers.featurizer.Featurizer`, raises ``ConformanceError``.
    """
    _ = dataset
    return _instantiate(cls, Featurizer, kwargs)


def check_featurizer_fit_transform(
    cls: type[Featurizer],
    dataset: Dataset | None = None,
    **kwargs: Any,
) -> None:
    r"""Check that *cls* fits, transforms and emits the blocks ``output_blocks`` declares.

    Raises ``ConformanceError`` if fitting or transforming fails, no block is
    produced, an entity-aligned block is not aligned with the entity IDs, or the
    produced entity-aligned blocks differ from the declared ones in name or format (global
    metadata blocks such as ``oneHot_categories`` are not declared).

    :param cls: Featurizer class to exercise.
    :param dataset: Dataset to featurize. Defaults to
        :func:`drevalpy.synthetic`, which suffices for a
        featurizer that reads no view; pass a dataset carrying the required views otherwise.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    dataset = dataset if dataset is not None else synthetic()
    instance = check_featurizer_instantiates(cls, **kwargs)
    source = feature_source_for(cls, dataset)
    entity_ids = source.entity_ids()

    result = _features(instance, source, entity_ids, fit=True)
    blocks = result.blocks
    _require(blocks, f"{cls.__name__}.transform returned no blocks")
    for name, block in blocks.items():
        if not block.entity_aligned:
            continue
        _require(
            len(block.values) == len(entity_ids),
            f"{cls.__name__} block {name!r} has {len(block.values)} rows for {len(entity_ids)} entities",
        )
    config = {**cls.default_hyperparameters(), **kwargs}
    declared = {name: str(block_format) for name, block_format in cls.output_blocks(config).items()}
    aligned = {name: str(block.format) for name, block in blocks.items() if block.entity_aligned}
    _require(
        not declared or declared == aligned,
        f"{cls.__name__} produced entity-aligned blocks {dict(sorted(aligned.items()))} "
        f"but output_blocks declares {dict(sorted(declared.items()))}",
    )


def check_featurizer_pickle_round_trip(
    cls: type[Featurizer],
    dataset: Dataset | None = None,
    **kwargs: Any,
) -> None:
    r"""Check that a fitted featurizer survives a joblib dump and load.

    A saved model pickles its fitted featurizer, so its fitted state must live in
    picklable attributes. This transforms through the loaded copy and requires
    identical output.

    :param cls: Featurizer class to exercise.
    :param dataset: Dataset to featurize; defaults to the synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.

    A featurizer that cannot be pickled, or whose loaded copy produces different features, raises
    ``ConformanceError``.
    """
    dataset = dataset if dataset is not None else synthetic()
    source = feature_source_for(cls, dataset)
    entity_ids = source.entity_ids()

    fitted = check_featurizer_instantiates(cls, **kwargs)
    expected = _features(fitted, source, entity_ids, fit=True)

    restored = _joblib_round_trip(fitted, cls)
    actual = _features(restored, source, entity_ids, fit=False)

    _require(
        set(actual.blocks) == set(expected.blocks),
        f"{cls.__name__} loaded from a pickle produced blocks {sorted(actual.blocks)}, "
        f"expected {sorted(expected.blocks)}",
    )
    for name, block in expected.blocks.items():
        _require(
            _same_values(actual.blocks[name], block),
            f"{cls.__name__} loaded from a pickle produced different features in block {name!r}; "
            "check that every attribute transform reads is picklable",
        )


def _same_values(got: FeatureBlock, want: FeatureBlock) -> bool:
    """Return whether two blocks hold the same values.

    Numeric values agree within float tolerance. A ragged block is compared entry by entry, each
    entry exactly, since ``==`` on an object array of arrays has no single truth value; other
    values are compared with ``==``.

    :param got: Block of the loaded copy.
    :param want: Block of the original.
    :returns: ``True`` if the values agree.
    """
    got_values, want_values = np.asarray(got.values), np.asarray(want.values)
    if got_values.shape != want_values.shape:
        return False
    if want_values.dtype.kind in "biufc":
        return bool(np.allclose(got_values, want_values, equal_nan=True))
    if want.format == FeatureFormat.RAGGED_SEQUENCE:
        return all(
            np.array_equal(got_entry, want_entry, equal_nan=np.asarray(want_entry).dtype.kind in "fc")
            for got_entry, want_entry in zip(got_values, want_values, strict=True)
        )
    return bool(np.all(got_values == want_values))


def _default_input(cls: type[Predictor]) -> PredictorInput:
    """Return the synthetic input a predictor check runs on when the caller passes none.

    A predictor that declares ``drug_inputs = Inputs.none()`` gets no drug features, as
    in a real run, where it is configured without a drug featurizer. The input carries the
    response layers the predictor declares in ``response_layers``.

    :param cls: Predictor class under check.
    :returns: A featurized :class:`PredictorInput` over the synthetic dataset.
    """
    if predictor_inputs(cls, Side.DRUG).kind is InputKind.NONE:
        return build_synthetic_input(synthetic(), n_drug_features=None, response_layers=cls.response_layers)
    return build_synthetic_input(synthetic(), response_layers=cls.response_layers)


def check_predictor_instantiates(
    cls: type[Predictor],
    data: PredictorInput | None = None,
    **kwargs: Any,
) -> Predictor:
    r"""Check that *cls* can be constructed with its declared defaults.

    :param cls: Predictor class to instantiate.
    :param data: Unused; accepted so every entry of :data:`PREDICTOR_CHECKS` takes
        the same arguments and a suite can parametrize over the tuple.
    :param \*\*kwargs: Constructor keyword arguments, typically ``hyperparameters=``.
    :returns: The constructed instance; a failed construction, or a result that is not a
        :class:`~drevalpy.plugin.Predictor`, raises ``ConformanceError``.
    """
    _ = data
    return _instantiate(cls, Predictor, kwargs)


def check_predictor_fit_predict(
    cls: type[Predictor],
    data: PredictorInput | None = None,
    **kwargs: Any,
) -> None:
    r"""Check that *cls* trains and returns one finite prediction per pair.

    An unfitted :class:`~drevalpy.plugin.MatrixPredictor` returns all-NaN, so the
    finiteness requirement is what distinguishes a predictor that trained from
    one that merely ran.

    Raises ``ConformanceError`` if fitting or predicting fails, or the predictions are
    the wrong length or not finite.

    :param cls: Predictor class to exercise.
    :param data: Featurized model input. Defaults to
        :func:`~drevalpy.testing.build_synthetic_input` over the synthetic
        dataset, without drug features for a predictor that reads none.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    data = data if data is not None else _default_input(cls)
    instance = check_predictor_instantiates(cls, **kwargs)

    instance.fit(data)
    predictions = np.asarray(instance.predict(data))

    _require(
        predictions.shape == (len(data),),
        f"{cls.__name__}.predict returned shape {predictions.shape}, expected ({len(data)},)",
    )
    _require(
        np.isfinite(predictions).all(),
        f"{cls.__name__}.predict returned non-finite values; an unfitted predictor returns all-NaN, "
        "so check that _fit stores the trained model",
    )


def check_predictor_pickle_round_trip(
    cls: type[Predictor],
    data: PredictorInput | None = None,
    **kwargs: Any,
) -> None:
    r"""Check that a trained predictor survives a joblib dump and load.

    A fitted predictor is persisted by pickling it, so its fitted state must live in
    picklable attributes.

    :param cls: Predictor class to exercise.
    :param data: Featurized model input; defaults to the synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.

    A predictor that cannot be pickled, or whose loaded copy predicts differently, raises
    ``ConformanceError``.
    """
    data = data if data is not None else _default_input(cls)

    trained = check_predictor_instantiates(cls, **kwargs)
    trained.fit(data)
    expected = np.asarray(trained.predict(data))
    _require(
        np.isfinite(expected).all(),
        f"{cls.__name__} produced non-finite predictions before the round trip, so it cannot be compared",
    )

    restored = _joblib_round_trip(trained, cls)
    actual = np.asarray(restored.predict(data))

    _require(
        np.allclose(actual, expected, equal_nan=False),
        f"{cls.__name__} loaded from a pickle predicted differently; "
        "check that __getstate__/__setstate__ keep every attribute _predict reads",
    )


def check_predictor_single_drug_routing(
    cls: type[Predictor],
    data: PredictorInput | None = None,
    **kwargs: Any,
) -> None:
    r"""Check that a single-drug predictor predicts NaN for a drug it was not trained on.

    DrEvalPy scores the pairs of an unseen drug as missing, so a single-drug predictor
    must return NaN for them rather than invent a prediction, such as the mean over the
    drugs it did see. The check holds out the first drug ID in sorted order, fits on the
    pairs of the other drugs and predicts the whole input. It returns without checking
    unless ``cls.scope`` is :attr:`~drevalpy.plugin.ModelScope.SINGLE_DRUG`.

    Raises ``ConformanceError`` if the input has pairs of fewer than two drugs, the
    held-out drug gets a non-NaN prediction, or a trained drug gets a non-finite one.

    :param cls: Predictor class to exercise.
    :param data: Featurized model input with pairs of at least two drugs; defaults to the
        synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    if cls.scope is not ModelScope.SINGLE_DRUG:
        return
    data = data if data is not None else _default_input(cls)
    drugs = np.unique(data.drug_ids)
    _require(
        len(drugs) >= 2,
        f"the input for {cls.__name__} has pairs of {len(drugs)} drug(s); the single-drug routing check "
        "holds one drug out and trains on the rest, so it needs pairs of at least two drugs",
    )
    held_out = drugs[0]
    unseen = data.drug_ids == held_out

    instance = check_predictor_instantiates(cls, **kwargs)
    instance.fit(data[~unseen])
    predictions = np.asarray(instance.predict(data))

    _require(
        predictions.shape == (len(data),),
        f"{cls.__name__}.predict returned shape {predictions.shape}, expected ({len(data)},)",
    )
    _require(
        np.isnan(predictions[unseen]).all(),
        f"{cls.__name__} predicted values for drug {held_out!r}, which it was not trained on; "
        "DrEvalPy scores unseen drugs as missing, so a single-drug predictor must return NaN for them",
    )
    _require(
        np.isfinite(predictions[~unseen]).all(),
        f"{cls.__name__} returned non-finite predictions for drugs it was trained on; "
        "check that _fit keeps one model per drug and _predict routes each pair to its drug's model",
    )


#: Every featurizer check, so a plugin's suite can parametrize over the set
#: rather than list them and drift when a check is added.
FEATURIZER_CHECKS: tuple[Callable[..., Any], ...] = (
    check_featurizer_instantiates,
    check_featurizer_fit_transform,
    check_featurizer_pickle_round_trip,
)

#: Every predictor check; see :data:`FEATURIZER_CHECKS`.
PREDICTOR_CHECKS: tuple[Callable[..., Any], ...] = (
    check_predictor_instantiates,
    check_predictor_fit_predict,
    check_predictor_pickle_round_trip,
    check_predictor_single_drug_routing,
)
