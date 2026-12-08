"""Conformance checks for the transductive/inductive contract of featurizers and predictors.

A component is *transductive* if its ``fit`` reads the features of unlabelled entities (those the model
will predict that have no training pair), or if its output for one entity depends on which other entities
are transformed or predicted with it. It declares so with ``register(..., transductive=True)``; every other
component is *inductive*. Reading the response of a pair that is not a training pair is allowed for no
component at all.

* :func:`check_predictor_label_blind` holds for every predictor: a prediction does not read ``data.response``.
* :func:`check_predictor_inductive` and :func:`check_featurizer_inductive` hold for a component not declared
  transductive: a pair's prediction, or an entity's features, do not depend on what is predicted or
  transformed with it, and ``fit`` reads no entity outside the ones it is given.
* :func:`check_predictor_transductive_gate` and :func:`check_featurizer_transductive_gate` hold for every
  component: the unlabelled entities reach a transductive component and never an inductive one.

The two inductive checks are blocking for the components of drevalpy itself. A plugin suite that wants a warning
instead of a failure while its components are adapted passes ``strict=False``: the finding is then raised through
``warnings.warn`` and the check returns. The other checks always raise. As the entries of
:data:`~drevalpy.testing.FEATURIZER_CHECKS` and :data:`~drevalpy.testing.PREDICTOR_CHECKS` take no ``strict``
(a keyword would reach the constructor), a suite binds it::

    functools.partial(check_featurizer_inductive, strict=False)
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from drevalpy.components.featurizers.featurizer import Featurizer
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.data import synthetic
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.predictor_input import PredictorInput, UnlabelledEntities

from ._support import ConformanceError, default_input, feature_source_for, instantiate, require, same_values
from .inputs import SEED

#: Tolerance of the comparison of two predictions of the same pair: they differ in the last bits when a
#: library batches a different number of rows, as a neural network does.
_RTOL = 1e-4
_ATOL = 1e-5

#: The accessors of :class:`FeatureSource` that take entity IDs.
_ID_ACCESSORS = ("view", "smiles", "target_genes", "graphs", "tissue")


def _report(message: str, *, strict: bool) -> None:
    """Raise :class:`ConformanceError` with *message*, or only warn when not *strict*.

    :param message: The finding.
    :param strict: Whether the finding is blocking.
    :raises ConformanceError: If *strict*.
    """
    if strict:
        raise ConformanceError(message)
    warnings.warn(message, stacklevel=3)


def _noise(values: np.ndarray) -> float:
    """Return the absolute difference below which two computations of *values* agree: float noise of its scale."""
    if values.dtype.kind not in "biufc":
        return 0.0
    return _ATOL * max(1.0, float(np.max(np.abs(np.nan_to_num(values)), initial=0.0)))


def _agree(got: np.ndarray, want: np.ndarray) -> bool:
    """Return whether two predictions of the same pairs agree, NaN with NaN."""
    return got.shape == want.shape and bool(np.allclose(got, want, rtol=_RTOL, atol=_noise(want), equal_nan=True))


def _outputs_agree(got: FeaturizerOutput, everything: FeaturizerOutput, rows: np.ndarray) -> bool:
    """Return whether *got* holds, per block, the rows *rows* of the features of *everything*."""
    if set(got.blocks) != set(everything.blocks):
        return False
    for name, block in got.blocks.items():
        want = replace(everything.blocks[name], values=everything.blocks[name].values[rows])
        if not same_values(block, want, rtol=_RTOL, atol=_noise(want.values)):
            return False
    return True


def _hold_out_samples(data: PredictorInput) -> tuple[PredictorInput, PredictorInput, UnlabelledEntities]:
    """Split *data* into a transductive training input and the pairs of its unlabelled samples.

    The last two samples in sorted order are unlabelled: the training input has none of their pairs, nor
    early-stopping pairs of them, and names them in ``unlabelled``.

    :param data: Input with pairs of at least three samples.
    :returns: The training input, the held-out pairs and the unlabelled entities.
    """
    samples = np.unique(data.sample_ids)
    require(len(samples) >= 3, f"the input has pairs of {len(samples)} sample(s); holding two out needs at least three")
    held = samples[-2:]
    held_pairs = np.isin(data.sample_ids, held)
    stopping = data.stopping
    if stopping is not None:
        stopping = stopping[~np.isin(stopping.sample_ids, held)]
    unlabelled = UnlabelledEntities(held, np.empty(0, dtype=data.drug_ids.dtype))
    return replace(data[~held_pairs], stopping=stopping, unlabelled=unlabelled), data[held_pairs], unlabelled


def _with_responses(data: PredictorInput, response: np.ndarray, layers: dict[str, np.ndarray]) -> PredictorInput:
    """Return *data* with its pair responses and response layers replaced."""
    return replace(data, pairs=replace(data.pairs, response=response, layers=layers))


def check_predictor_label_blind(cls: type[Predictor], batch: PredictorInput | None = None, **kwargs: Any) -> None:
    r"""Check that predictions do not read ``data.response``, which is ``NaN`` where a pair is predicted.

    The predictor is fitted once and predicts the same pairs with their real responses, with ``NaN`` and
    with large random values, as well as with random response layers; the predictions must agree. A transductive
    predictor is fitted with two samples unlabelled and predicts their pairs,
    the pairs whose responses it must never have seen.

    A predictor whose predictions change raises ``ConformanceError``.

    :param cls: Predictor class to exercise.
    :param batch: Featurized model input with pairs of at least three samples; defaults to the synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    batch = batch if batch is not None else default_input(cls)
    train, predicted = (batch, batch)
    if cls.transductive:
        train, predicted, _ = _hold_out_samples(batch)
    instance = instantiate(cls, Predictor, kwargs)
    instance.fit(train)
    expected = np.asarray(instance.predict(predicted))

    rng = np.random.default_rng(SEED)
    n_pairs = len(predicted)
    garbage = {
        "NaN": (np.full(n_pairs, np.nan), {name: np.full(n_pairs, np.nan) for name in predicted.response_layers}),
        "random": (
            rng.normal(scale=1e3, size=n_pairs),
            {name: rng.normal(scale=1e3, size=n_pairs) for name in predicted.response_layers},
        ),
    }
    for kind, (response, layers) in garbage.items():
        actual = np.asarray(instance.predict(_with_responses(predicted, response, layers)))
        require(
            _agree(actual, expected),
            f"{cls.__name__} predicted differently when the responses of the pairs to predict were {kind}; "
            "a prediction must not read data.response, which is the label it is asked to predict",
        )


def check_predictor_inductive(
    cls: type[Predictor], batch: PredictorInput | None = None, *, strict: bool = True, **kwargs: Any
) -> None:
    r"""Check that a pair's prediction does not depend on the other pairs predicted with it.

    Returns without checking for a predictor declared transductive. Otherwise the predictor is fitted once and
    predicts all pairs, then a random half, a single pair and a permutation of them; each pair must get the
    same prediction. A predictor that normalises a batch by its own statistics fails this.

    :param cls: Predictor class to exercise.
    :param batch: Featurized model input; defaults to the synthetic one.
    :param strict: Raise ``ConformanceError`` on a finding; when ``False``, warn instead.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    if cls.transductive:
        return
    batch = batch if batch is not None else default_input(cls)
    instance = instantiate(cls, Predictor, kwargs)
    instance.fit(batch)
    expected = np.asarray(instance.predict(batch))

    order = np.random.default_rng(SEED).permutation(len(batch))
    for name, rows in (
        ("a random half", np.sort(order[: len(order) // 2])),
        ("a single one", order[:1]),
        ("a permutation", order),
    ):
        actual = np.asarray(instance.predict(batch[rows]))
        if not _agree(actual, expected[rows]):
            _report(
                f"{cls.__name__} predicted a pair differently when predicted with other pairs ({name}); a "
                "predictor whose prediction depends on the other pairs predicted with it must be registered "
                "with transductive=True",
                strict=strict,
            )
            return


def check_predictor_transductive_gate(cls: type[Predictor], batch: PredictorInput | None = None, **kwargs: Any) -> None:
    r"""Check that ``fit`` gives the unlabelled entities to a transductive predictor and to no other.

    Fits through :meth:`~drevalpy.plugin.Predictor.fit` an input naming unlabelled samples and records the
    ``data.unlabelled`` its ``_fit`` receives.

    :param cls: Predictor class to exercise.
    :param batch: Featurized model input with pairs of at least three samples; defaults to the synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    batch = batch if batch is not None else default_input(cls)
    train, _, held = _hold_out_samples(batch)
    received: list[UnlabelledEntities | None] = []

    def _fit(self: Predictor, data: PredictorInput) -> None:
        received.append(data.unlabelled)
        cls._fit(self, data)

    probe = type(cls.__name__, (cls,), {"_fit": _fit})
    instantiate(probe, Predictor, kwargs).fit(train)

    require(len(received) == 1, f"{cls.__name__}._fit ran {len(received)} times for one fit, expected once")
    unlabelled = received[0]
    if cls.transductive:
        require(
            unlabelled is not None and np.array_equal(unlabelled.sample_ids, held.sample_ids),
            f"{cls.__name__} is transductive but its _fit did not receive the unlabelled samples",
        )
    else:
        require(
            unlabelled is None,
            f"{cls.__name__} is not registered with transductive=True but its _fit received the unlabelled entities",
        )


class _RecordingSource(FeatureSource):
    """A feature source that records the ID of every entity read through an accessor taking IDs."""

    def __init__(self, dataset: Dataset, side: Side) -> None:
        """Wrap *dataset* on *side*.

        :param dataset: The backing dataset.
        :param side: The side to read.
        """
        super().__init__(dataset, side)
        self.read: set[str] = set()
        for name in _ID_ACCESSORS:
            setattr(self, name, self._recording(name, getattr(self, name)))

    def _recording(self, name: str, accessor: Callable[..., Any]) -> Callable[..., Any]:
        """Return *accessor* noting the IDs it is called with."""
        position = 1 if name == "view" else 0

        def read(*args: Any, **kwargs: Any) -> Any:
            ids = kwargs["ids"] if "ids" in kwargs else args[position]
            self.read.update(str(entity) for entity in ids)
            return accessor(*args, **kwargs)

        return read


def _split_entities(source: FeatureSource) -> tuple[np.ndarray, np.ndarray]:
    """Return the first two thirds of the entities of *source* and the rest."""
    ids = source.entity_ids()
    require(len(ids) >= 3, f"the dataset has {len(ids)} {source.side} entities; the check needs at least three")
    cut = 2 * len(ids) // 3
    return ids[:cut], ids[cut:]


def check_featurizer_inductive(
    cls: type[Featurizer], dataset: Dataset | None = None, *, strict: bool = True, **kwargs: Any
) -> None:
    r"""Check that an entity's features depend on no other entity, nor does ``fit`` read one.

    Returns without checking for a featurizer declared transductive. Otherwise:

    * ``fit`` is given two thirds of the entities and may read the views and annotations of those only; the
      IDs it passes to the :class:`~drevalpy.types.data.feature_source.FeatureSource` are recorded.
    * ``transform`` of every entity, then of a random half, one entity and a permutation of them, must give
      each entity the same features.

    :param cls: Featurizer class to exercise.
    :param dataset: Dataset to featurize; defaults to the synthetic one, which suffices for a featurizer that
        reads no view.
    :param strict: Raise ``ConformanceError`` on a finding; when ``False``, warn instead.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    from drevalpy.models._feature_preparation import fit_featurizer, prepare_features

    dataset = dataset if dataset is not None else synthetic()
    instance = instantiate(cls, Featurizer, kwargs)
    if instance.transductive:
        return
    source = feature_source_for(cls, dataset)
    recording = _RecordingSource(dataset, source.side)
    train, _ = _split_entities(source)

    fit_featurizer(instance, recording, train, None)
    outside = sorted(recording.read - {str(entity) for entity in train})
    if outside:
        _report(
            f"{cls.__name__}.fit read the features of {len(outside)} entities it was not fitted on "
            f"(first few: {outside[:3]}); a featurizer that fits on unlabelled entities must be registered "
            "with transductive=True",
            strict=strict,
        )

    ids = source.entity_ids()
    everything = prepare_features(instance, source, ids)
    order = np.random.default_rng(SEED).permutation(ids)
    for name, subset in (
        ("a random half", order[: len(order) // 2]),
        ("a single one", order[:1]),
        ("a permutation", order),
    ):
        part = prepare_features(instance, source, subset)
        rows = everything.rows_for(subset)
        same = _outputs_agree(part, everything, rows)
        if not same:
            _report(
                f"{cls.__name__} transformed an entity differently when transformed with other entities ({name}); a "
                "featurizer whose output depends on the other entities transformed with it must be "
                "registered with transductive=True",
                strict=strict,
            )
            return


def check_featurizer_transductive_gate(cls: type[Featurizer], dataset: Dataset | None = None, **kwargs: Any) -> None:
    r"""Check that ``fit`` gives the unlabelled entities to a transductive featurizer and to no other.

    Fits through :func:`~drevalpy.models._feature_preparation.fit_featurizer` with a third of the entities
    unlabelled and records the ``FitEntities.unlabelled`` its ``fit`` receives.

    :param cls: Featurizer class to exercise.
    :param dataset: Dataset to featurize; defaults to the synthetic one.
    :param \*\*kwargs: Constructor keyword arguments.
    """
    from drevalpy.models._feature_preparation import fit_featurizer

    dataset = dataset if dataset is not None else synthetic()
    source = feature_source_for(cls, dataset)
    train, unlabelled = _split_entities(source)
    received: list[np.ndarray | None] = []

    def fit(self: Featurizer, source: FeatureSource, entities: Any) -> Featurizer:
        received.append(entities.unlabelled)
        return cls.fit(self, source, entities)

    probe = type(cls.__name__, (cls,), {"fit": fit})
    instance = instantiate(probe, Featurizer, kwargs)
    fit_featurizer(instance, source, train, None, unlabelled_ids=unlabelled)

    require(len(received) == 1, f"{cls.__name__}.fit ran {len(received)} times for one fit, expected once")
    if instance.transductive:
        require(
            received[0] is not None and np.array_equal(received[0], unlabelled),
            f"{cls.__name__} is transductive but its fit did not receive the unlabelled entities",
        )
    else:
        require(
            received[0] is None,
            f"{cls.__name__} is not registered with transductive=True but its fit received the unlabelled entities",
        )
