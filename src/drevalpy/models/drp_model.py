"""The public model runtime: one named recipe and its fitted featurizers, predictor and response transformation.

``DRPModel`` builds fresh components from its :class:`~drevalpy.models.spec.ModelSpec` on every
``train`` call and owns all fitted state. Related concerns live in their own modules:

* ``spec.py``: the frozen ``ModelSpec``, reused across folds and tuning trials;
* ``_feature_preparation.py``: featurizing the entities and dropping the pairs a component's
  missing-input policy rejects;
* ``response_transformation/``: the optional response transformation;
* ``components/featurizers/_randomized.py``: the wrapper that randomizes a featurizer's output on a
  randomized dataset;
* ``_archive.py``: the versioned single-ZIP archive of a saved model;
* ``drevalpy/execution/_tracking.py``: Weights & Biases tracking, outside ``DRPModel``.

A single-drug model whose spec has drug hyperparameters (per-drug tuning chooses them) fits each drug as a model of
its own: one ``DRPModel`` per drug of the training scope, built from :meth:`ModelSpec.for_drug
<drevalpy.models.spec.ModelSpec.for_drug>` by :func:`fit_drug_model`. A drug's values may set featurizer
hyperparameters, so the drugs cannot share one featurizer object, but each drug model fits its featurizers on the
usable entities of the whole training scope (and the whole early-stopping scope), as an untuned single-drug model
does, so a drug with a handful of pairs still gets a featurizer fitted on every training sample. Its response
transformation and predictor fit on the drug's own pairs. A drug model keeps the pairs whose entities the whole-scope
featurizer fit found usable. Drugs whose values give the same featurizer fit share it through one
:class:`~drevalpy.models._featurizer_cache.FeaturizerFitCache` per run, which :meth:`DRPModel._fit_drug_models` opens in
a temporary directory of its own. A cached fit seeds itself from its cache key, and each drug's predictor fit is
seeded from a run seed and the drug id, so neither depends on which drug fitted a shared featurizer first. The drug
models are fitted in ``n_jobs`` worker processes through
:func:`~drevalpy.components.predictors.abstract.single_drug.run_per_drug`.

A transductive model (:attr:`ModelSpec.transductive <drevalpy.models.spec.ModelSpec.transductive>`) is fitted with
the ``unlabelled_scope`` it will be asked to predict. Its unlabelled entities, per side, are the samples and drugs
with a position in that scope and in no usable training or early-stopping pair of the whole scope (of every drug, for
a drug model), kept when the side's featurizer finds them usable; no response, layer or pair of the scope is read. A
transductive featurizer gets them in ``FitEntities.unlabelled``. A transductive predictor gets, in
``data.unlabelled``, every entity the fit saw (the usable entities of the whole scope and the unlabelled ones) that
has no pair among its own training and early-stopping pairs, and the entity tables hold their rows. The model keeps
the entities it saw, per side whose component is transductive, and :meth:`DRPModel.predict` raises
:class:`~drevalpy.errors.TransductiveScopeError` for a pair outside them. An inductive model ignores the scope.
"""

from __future__ import annotations

import random
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from upath import UPath

from drevalpy._utils.accelerator import ensure_available
from drevalpy._utils.n_jobs import check_n_jobs, cpu_limits
from drevalpy._utils.seed import keyed_seed, seed_everything
from drevalpy.components.featurizers._randomized import RandomizedFeaturizer
from drevalpy.components.featurizers.featurizer import CONCAT
from drevalpy.components.predictors.abstract.single_drug import run_per_drug
from drevalpy.errors import NotFittedError, TransductiveScopeError
from drevalpy.models._feature_preparation import (
    entity_isin,
    fit_featurizer,
    prepare_features,
    unique_entity_ids,
    usable_pairs,
)
from drevalpy.models._featurizer_cache import FeaturizerFitCache, featurizer_config_key
from drevalpy.models.config.immutable import thaw_value
from drevalpy.models.hyperparameters import PREDICTOR_SLOT, component_values
from drevalpy.models.response_transformation._pipeline_ops import (
    apply_response_transformation,
    fit_response_transformation,
    group_labels,
)
from drevalpy.models.spec import ModelSpec
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.predictor_input import PredictorInput, UnlabelledEntities
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.data.selection_mask import SelectionMask
from drevalpy.types.data.training_context import TrainingContext

if TYPE_CHECKING:
    from collections.abc import Mapping

    from drevalpy.components.featurizers.featurizer import Featurizer
    from drevalpy.components.predictors.abstract.base import Predictor
    from drevalpy.models.config import FeaturizerConfig
    from drevalpy.models.response_transformation import ResponseTransformer
    from drevalpy.types.randomization import Randomization


def validate_fit_scopes(
    dataset: Dataset, scope: SelectionMask, stopping: SelectionMask | None, unlabelled: SelectionMask | None = None
) -> None:
    """Check dataset-backed selections without imposing split-mode entity rules.

    :param dataset: Dataset that *scope* and *stopping* index into.
    :param scope: Training or prediction positions.
    :param stopping: Optional disjoint stopping positions.
    :param unlabelled: Optional positions a transductive model will predict, disjoint from both.
    :raises TypeError: If inputs do not meet the public model contract.
    :raises ValueError: If scope shapes differ or fitting selections overlap.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError("Model operations require a Dataset")
    for selection in (part for part in (scope, stopping, unlabelled) if part is not None):
        if not isinstance(selection, SelectionMask):
            raise TypeError("Model scope must be a SelectionMask")
        if selection.shape != dataset.response_matrix.shape:
            raise ValueError("Model scope shape must match the dataset response matrix")
    if stopping is not None and np.any(scope.mask & stopping.mask):
        raise ValueError("Training and early-stopping scopes must be response-disjoint")
    if unlabelled is not None and np.any(
        unlabelled.mask & (scope.mask if stopping is None else scope.mask | stopping.mask)
    ):
        raise ValueError("The unlabelled scope must be disjoint from the training and early-stopping scopes")


class ModelState(Enum):
    """Training outcome of a model."""

    UNTRAINED = "untrained"
    EMPTY = "empty"
    FITTED = "fitted"


def _build_featurizer(
    config: FeaturizerConfig, slot: str, values: Mapping[str, Any], randomization: Randomization | None
) -> Featurizer:
    if config.name == CONCAT:
        children = [_build_featurizer(child, slot, values, randomization) for child in (config.featurizers or ())]
        return config.create_instance({"featurizers": children})
    kwargs = component_values(values, slot, config.selector)
    featurizer = config.create_instance(kwargs)
    views = config.featurizer_class.views({**config.leaf_kwargs(), **kwargs})
    if randomization is None or set(randomization.views).isdisjoint(views):
        return featurizer
    return RandomizedFeaturizer(featurizer, randomization, views)


def _build_featurizers(
    spec: ModelSpec, randomization: Randomization | None = None
) -> tuple[Featurizer | None, Featurizer | None]:
    """Instantiate fresh featurizers with the spec's hyperparameters.

    :param spec: Model spec.
    :param randomization: The randomization of the dataset the model is trained on; each leaf
        featurizer that reads a randomized view is wrapped in a ``RandomizedFeaturizer``.
    :returns: Sample featurizer and optional drug featurizer.
    """
    roots = spec.config.featurizers()
    sample, drug = (
        _build_featurizer(roots[side], f"{side}_featurizer", spec.hyperparameters, randomization)
        if side in roots
        else None
        for side in (Side.SAMPLE, Side.DRUG)
    )
    return sample, drug


def _build_components(
    spec: ModelSpec, randomization: Randomization | None = None
) -> tuple[Featurizer | None, Featurizer | None, Predictor]:
    """Instantiate fresh featurizers and predictor with the spec's hyperparameters.

    :param spec: Model spec.
    :param randomization: The randomization of the dataset the model is trained on; each leaf
        featurizer that reads a randomized view is wrapped in a ``RandomizedFeaturizer``.
    :returns: Sample featurizer, optional drug featurizer and predictor.
    """
    config, values = spec.config, spec.hyperparameters
    sample, drug = _build_featurizers(spec, randomization)
    # A plain string: networks pass their hyperparameters to Lightning's ``save_hyperparameters``, and a checkpoint
    # holding the enum cannot be reloaded with ``torch.load(weights_only=True)``.
    predictor = config.predictor.create_instance(
        {
            **component_values(values, PREDICTOR_SLOT, config.predictor.name),
            "prediction_mode": str(config.prediction_mode.value),
        }
    )
    return sample, drug, predictor


def usable_pair_mask(spec: ModelSpec, dataset: Dataset) -> np.ndarray:
    """Return which pairs of *dataset* have a sample and a drug that every featurizer of *spec* accepts.

    The ``valid_mask`` of each featurizer decides, as it does when the model is fitted; a pair's response is not read.

    :param spec: Model spec.
    :param dataset: Dataset whose entities are checked.
    :returns: Boolean matrix of the shape of the response matrix, ``True`` at the usable pairs.
    """
    sample_featurizer, drug_featurizer = _build_featurizers(spec, dataset.randomization)
    sample_source, drug_source = FeatureSource(dataset, Side.SAMPLE), FeatureSource(dataset, Side.DRUG)
    samples = np.ones(len(dataset.sample_ids), dtype=bool)
    drugs = np.ones(len(dataset.drug_ids), dtype=bool)
    if sample_featurizer is not None:
        samples = np.asarray(sample_featurizer.valid_mask(sample_source, dataset.sample_ids), dtype=bool)
    if drug_featurizer is not None:
        drugs = np.asarray(drug_featurizer.valid_mask(drug_source, dataset.drug_ids), dtype=bool)
    return samples[:, None] & drugs[None, :]


def _featurizer_slots(spec: ModelSpec) -> list[str]:
    """Return the featurizer slots *spec* configures, such as ``sample_featurizer``; ``DRPModel._<slot>`` holds each."""
    return [f"{side}_featurizer" for side in (Side.SAMPLE, Side.DRUG) if side in spec.config.featurizers()]


class DRPModel:
    """Train, predict, and persist a model built from an immutable ``ModelSpec``.

    Predictions always have one value per requested response position, in the
    dataset's original response units. The model owns all fitted state, including
    feature preprocessing and response transformation.
    """

    def __init__(
        self,
        spec: ModelSpec,
        hyperparameters: Mapping[str, Any] | None = None,
        *,
        check_values: bool = True,
        response_transformation: ResponseTransformer | None = None,
    ) -> None:
        """Configure a fresh model without training any components.

        :param spec: Zoo preset or custom component configuration.
        :param hyperparameters: Optional overrides under short or qualified keys, applied with
            :meth:`ModelSpec.with_hyperparameters`.
        :param check_values: Passed to :meth:`ModelSpec.with_hyperparameters`; ``False`` accepts
            *hyperparameters* outside the search space.
        :param response_transformation: Cloneable, invertible response transformation prototype.
        :raises TypeError: If spec is not a ModelSpec.
        """
        if not isinstance(spec, ModelSpec):
            raise TypeError("DRPModel requires a ModelSpec; use ModelSpec.from_name(name) for a zoo preset")
        self._spec = spec.with_hyperparameters(hyperparameters, check_values=check_values) if hyperparameters else spec
        self._response_transformation = response_transformation
        self._fitted_response_transformation: ResponseTransformer | None = None
        self._sample_featurizer: Featurizer | None = None
        self._drug_featurizer: Featurizer | None = None
        self._predictor: Predictor | None = None
        self._drug_models: dict[str, DRPModel] = {}
        # Optional record of labelled predictor inputs, local to a fit and never archived.
        self._fit_positions: list[np.ndarray] | None = None
        self._measure: str | None = None
        #: The entities a transductive fit saw, per side whose component is transductive; ``None`` for an inductive one.
        self._transductive_entities: dict[Side, np.ndarray] | None = None
        self.state = ModelState.UNTRAINED

    @property
    def spec(self) -> ModelSpec:
        """Unfitted specification, including the hyperparameter values, bound to this model."""
        return self._spec

    @property
    def name(self) -> str:
        """Public name used by results, saved models, and logging."""
        return self.spec.name

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """Independent copy of the model's values under qualified keys."""
        return thaw_value(self.spec.hyperparameters)

    @property
    def drug_hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Independent copy of the model's drug hyperparameters: per drug, the values it uses instead."""
        return thaw_value(self.spec.drug_hyperparameters)

    def is_fitted(self) -> bool:
        """Return whether training or loading produced a fitted predictor.

        :returns: True only for a fitted model.
        """
        return self.state == ModelState.FITTED

    @property
    def measure(self) -> str | None:
        """The response measure the model was trained on, such as ``LN_IC50``; ``None`` before training."""
        return self._measure

    def _reset(self) -> None:
        """Discard everything fitted."""
        self.state = ModelState.UNTRAINED
        self._measure = None
        self._fitted_response_transformation = None
        self._sample_featurizer = self._drug_featurizer = self._predictor = None
        self._drug_models = {}
        if self._fit_positions is not None:
            self._fit_positions.clear()
        self._transductive_entities = None

    def _check_fitted(self) -> None:
        """Raise unless the model trained or loaded.

        :raises NotFittedError: If the model has not been trained or loaded, or its training data was empty.
        """
        if not self.is_fitted():
            raise NotFittedError(f"Model {self.name!r} has not been trained; call train() or load() first")

    def _fitted_predictor(self) -> Predictor:
        """Return the predictor of a model without drug hyperparameters that trained or loaded.

        ``NotFittedError`` is raised as :meth:`_check_fitted` raises it.

        :returns: The fitted predictor.
        """
        self._check_fitted()
        return cast("Predictor", self._predictor)

    def train(
        self,
        dataset: Dataset,
        scope: SelectionMask,
        *,
        early_stopping_scope: SelectionMask | None = None,
        unlabelled_scope: SelectionMask | None = None,
        model_checkpoint_dir: str | UPath | None = None,
        n_jobs: int = 1,
    ) -> None:
        """Start a fresh fit using training and optional disjoint stopping data.

        A model that requires an accelerator raises ``DrEvalError`` when torch finds none.
        A transductive model can afterwards predict only the entities of *scope*, *early_stopping_scope* and
        *unlabelled_scope*.

        :param dataset: Response matrix and raw features. On a dataset with a
            :attr:`~drevalpy.types.data.dataset.Dataset.randomization`, the model randomizes the output of
            each featurizer that reads a randomized view, in this fit and in every prediction after it.
        :param scope: Training response positions.
        :param early_stopping_scope: Disjoint positions used only for stopping.
        :param unlabelled_scope: Disjoint positions the model will be asked to predict. A transductive model sees
            the features of their samples and drugs, never their responses; an inductive model ignores them.
        :param model_checkpoint_dir: Directory for component training checkpoints. When omitted, a temporary
            directory is used for this fit and removed afterwards.
        :param n_jobs: Number of CPUs the fit may use; ``-1`` uses all CPUs. A single-drug predictor fits its
            per-drug models in that many worker processes, and every other model fits with that many threads at
            most (:func:`~drevalpy._utils.n_jobs.cpu_limits`). It changes the time a fit takes, not its result beyond
            the last bits of a multithreaded sum.
        """
        self._train(
            dataset,
            scope,
            early_stopping_scope,
            unlabelled_scope,
            model_checkpoint_dir=model_checkpoint_dir,
            n_jobs=n_jobs,
            drug_id=None,
            featurizer_cache=None,
            predictor_seed=None,
        )

    def _train(
        self,
        dataset: Dataset,
        scope: SelectionMask,
        early_stopping_scope: SelectionMask | None,
        unlabelled_scope: SelectionMask | None,
        *,
        model_checkpoint_dir: str | UPath | None,
        n_jobs: int,
        drug_id: str | None,
        featurizer_cache: FeaturizerFitCache | None,
        predictor_seed: int | None,
    ) -> None:
        """Run :meth:`train`, optionally as the model of one drug of a fold-wide scope.

        :param dataset: Response matrix and raw features.
        :param scope: Training response positions.
        :param early_stopping_scope: Disjoint positions used only for stopping.
        :param unlabelled_scope: Disjoint positions the model will predict, which a transductive model sees.
        :param model_checkpoint_dir: Directory for component training checkpoints, or ``None`` for a temporary one.
        :param n_jobs: CPUs of the fit: worker processes of a single-drug predictor or of the drug models, threads
            of any other.
        :param drug_id: The drug this model is the model of: its response transformation and predictor fit on the
            drug's pairs of *scope*, its featurizers on the whole of *scope*. ``None`` trains on *scope* alone.
        :param featurizer_cache: Run-scoped cache of featurizer fits, used with a *drug_id*.
        :param predictor_seed: Seed every RNG is set to after the featurizers fit and before the predictor fits, or
            ``None`` to leave the RNGs as the featurizer fits left them.
        :raises ValueError: If *drug_id* is given for a spec with drug hyperparameters or one the dataset lacks.
        """
        check_n_jobs(n_jobs)
        ensure_available(self.spec.accelerator, self.name)
        column = None
        if drug_id is not None:
            if self.spec.drug_hyperparameters:
                raise ValueError("A model with drug hyperparameters fits each drug itself and takes no drug_id")
            columns = np.flatnonzero(dataset.drug_ids.astype(str) == drug_id)
            if len(columns) == 0:
                raise ValueError(f"Drug {drug_id!r} is not in the dataset")
            column = int(columns[0])
        self._reset()
        if not self.spec.transductive:
            unlabelled_scope = None
        directory = (
            tempfile.TemporaryDirectory(prefix="drevalpy-checkpoints-")
            if model_checkpoint_dir is None
            else nullcontext(model_checkpoint_dir)
        )
        with directory as checkpoint_dir, cpu_limits(n_jobs):
            context = TrainingContext(checkpoint_dir=UPath(checkpoint_dir), n_jobs=n_jobs)
            if self.spec.drug_hyperparameters:
                self._fit_drug_models(dataset, scope, early_stopping_scope, unlabelled_scope, training_context=context)
            else:
                self._sample_featurizer, self._drug_featurizer, predictor = _build_components(
                    self.spec, dataset.randomization
                )
                self._predictor = predictor
                self._fit(
                    predictor,
                    dataset,
                    scope,
                    early_stopping_scope,
                    unlabelled_scope,
                    training_context=context,
                    drug_column=column,
                    featurizer_cache=featurizer_cache,
                    predictor_seed=predictor_seed,
                )
        self._measure = dataset.measure

    def _fit_drug_models(
        self,
        dataset: Dataset,
        scope: SelectionMask,
        early_stopping_scope: SelectionMask | None,
        unlabelled_scope: SelectionMask | None,
        *,
        training_context: TrainingContext,
    ) -> None:
        """Fit one model per drug with an observed response in *scope*, each with its predictor on its drug's pairs.

        :param dataset: Response matrix and raw features.
        :param scope: Training response positions.
        :param early_stopping_scope: Disjoint positions used only for stopping.
        :param unlabelled_scope: Disjoint positions of all drugs a transductive model sees, or ``None``.
        :param training_context: Checkpoint directory the drug models share and the number of worker processes.
        """
        validate_fit_scopes(dataset, scope, early_stopping_scope, unlabelled_scope)
        observed = scope.mask & ~np.isnan(dataset.response_matrix)
        run_seed = random.getrandbits(32)
        tasks = [
            (drug_id, keyed_seed(run_seed, drug_id))
            for drug_id in dataset.drug_ids[np.flatnonzero(observed.any(axis=0))].astype(str)
        ]
        with tempfile.TemporaryDirectory(prefix="drevalpy-featurizer-fits-") as cache_dir:
            cache = FeaturizerFitCache(UPath(cache_dir), run_seed)
            fit_one = partial(
                _fit_listed_drug_model,
                self.spec,
                dataset,
                scope,
                early_stopping_scope,
                unlabelled_scope,
                self._response_transformation,
                cache,
                training_context.checkpoint_dir,
                self._fit_positions is not None,
            )
            self._drug_models = run_per_drug(fit_one, tasks, training_context.n_jobs)
            for model in self._drug_models.values():
                if self._fit_positions is not None and model._fit_positions is not None:
                    self._fit_positions.extend(model._fit_positions)
                    model._fit_positions = None
                if model.is_fitted():
                    for slot in _featurizer_slots(model.spec):
                        setattr(model, f"_{slot}", cache.load(featurizer_config_key(slot, model.spec.hyperparameters)))
        fitted = any(model.is_fitted() for model in self._drug_models.values())
        self.state = ModelState.FITTED if fitted else ModelState.EMPTY

    def _fit(
        self,
        predictor: Predictor,
        dataset: Dataset,
        scope: SelectionMask,
        early_stopping_scope: SelectionMask | None,
        unlabelled_scope: SelectionMask | None,
        *,
        training_context: TrainingContext,
        drug_column: int | None = None,
        featurizer_cache: FeaturizerFitCache | None = None,
        predictor_seed: int | None = None,
    ) -> None:
        validate_fit_scopes(dataset, scope, early_stopping_scope, unlabelled_scope)
        layers = predictor.response_layers
        fold_scope, fold_stopping = scope, early_stopping_scope
        if drug_column is not None:
            scope = scope.of_drug(drug_column)
            early_stopping_scope = None if early_stopping_scope is None else early_stopping_scope.of_drug(drug_column)
        raw = ResponseTable.from_dataset(dataset, scope, observed_only=True, layers=layers)
        if len(raw) == 0:
            self.state = ModelState.EMPTY
            return
        self._fitted_response_transformation = fit_response_transformation(
            self._response_transformation, raw.response, group_labels(self._response_transformation, dataset, raw)
        )
        output = self._transform_responses(dataset, raw)
        stopping = (
            self._transform_responses(
                dataset, ResponseTable.from_dataset(dataset, early_stopping_scope, observed_only=True, layers=layers)
            )
            if early_stopping_scope is not None
            else None
        )
        sample_input, drug_input = self._feature_sources(dataset)
        sides = (("sample_ids", self._sample_featurizer, sample_input), ("drug_ids", self._drug_featurizer, drug_input))
        if drug_column is None:
            output, stopping = fit_pairs = usable_pairs(output, stopping, sides)
        else:
            fit_pairs = _whole_scope_pairs(self.spec, dataset, fold_scope, fold_stopping, sides, featurizer_cache)
            output, stopping = _keep_usable_entities(output, stopping, fit_pairs, sides)
        if len(output) == 0:
            self.state = ModelState.EMPTY
            return
        unlabelled = None
        if self.spec.transductive:
            unlabelled = _unlabelled_entities(self.spec, dataset, unlabelled_scope, fit_pairs, sides, featurizer_cache)
            self._transductive_entities = _seen_entities(
                self.spec, dataset, (fold_scope, fold_stopping, unlabelled_scope), predictor
            )
        data = self._predictor_input(
            output,
            sample_input,
            drug_input,
            fitting=True,
            early_stopping=stopping,
            training_context=training_context,
            fit_pairs=fit_pairs,
            featurizer_cache=featurizer_cache,
            unlabelled=unlabelled,
        )
        valid = predictor._valid_pair_mask(data)
        if not valid.any():
            self.state = ModelState.EMPTY
            return
        if self._fit_positions is not None:
            self._fit_positions.append(_pair_positions(dataset, data, valid & ~np.isnan(data.response)))
        if predictor_seed is not None:
            seed_everything(predictor_seed)
        predictor.fit(data)
        self.state = ModelState.FITTED

    def _transform_responses(self, dataset: Dataset, response: ResponseTable) -> ResponseTable:
        """Apply the fitted response transformation to *response*, leaving layers untouched."""
        transformation = self._fitted_response_transformation
        return replace(
            response,
            response=apply_response_transformation(
                transformation, response.response, groups=group_labels(transformation, dataset, response)
            ),
        )

    def _feature_sources(self, dataset: Dataset) -> tuple[FeatureSource, FeatureSource | None]:
        sample_source = FeatureSource(dataset, Side.SAMPLE)
        drug_source = FeatureSource(dataset, Side.DRUG) if self._drug_featurizer is not None else None
        return sample_source, drug_source

    def _predictor_input(
        self,
        response: ResponseTable,
        sample_input: FeatureSource,
        drug_input: FeatureSource | None,
        *,
        fitting: bool = False,
        early_stopping: ResponseTable | None = None,
        training_context: TrainingContext | None = None,
        fit_pairs: tuple[ResponseTable, ResponseTable | None] | None = None,
        featurizer_cache: FeaturizerFitCache | None = None,
        unlabelled: Mapping[str, np.ndarray] | None = None,
    ) -> PredictorInput:
        """Featurize *response* (and *early_stopping*) into the predictor's input.

        :param response: Pairs to featurize.
        :param sample_input: Sample feature source.
        :param drug_input: Drug feature source, if the model has a drug featurizer.
        :param fitting: Whether to fit the featurizers first.
        :param early_stopping: Early-stopping pairs of a fit.
        :param training_context: Training context handed to the predictor.
        :param fit_pairs: The usable pairs the featurizers fit on; ``None`` fits on *response* and *early_stopping*.
        :param featurizer_cache: Run-scoped cache the featurizer fits go through, or ``None``.
        :param unlabelled: The unlabelled entities of a transductive fit, by pair attribute (``sample_ids``,
            ``drug_ids``), from :func:`_unlabelled_entities`; ``None`` for an inductive fit. A transductive predictor
            also gets them, and the entities it has no pair of, in ``data.unlabelled``, with rows in the entity tables.
        :returns: The predictor input.
        """
        fit_train, fit_stopping = fit_pairs if fit_pairs is not None else (response, early_stopping)
        to_predictor = unlabelled is not None and self._predictor is not None and self._predictor.transductive
        results, predictor_unlabelled = [], {}
        for slot, attr, featurizer, source in (
            ("sample_featurizer", "sample_ids", self._sample_featurizer, sample_input),
            ("drug_featurizer", "drug_ids", self._drug_featurizer, drug_input),
        ):
            all_ids = _labelled_ids(attr, response, early_stopping)
            if to_predictor and unlabelled is not None:
                fitted_on = _labelled_ids(attr, fit_train, fit_stopping)
                seen = unique_entity_ids(np.concatenate([fitted_on, unlabelled[attr]]))
                predictor_unlabelled[attr] = seen[~entity_isin(seen, all_ids)]
                all_ids = np.concatenate([all_ids, predictor_unlabelled[attr]])
            if featurizer is None or source is None:
                results.append(FeaturizerOutput(unique_entity_ids(all_ids), {}))
                continue
            if fitting:
                featurizer = fit_featurizer(
                    featurizer,
                    source,
                    getattr(fit_train, attr),
                    None if fit_stopping is None else getattr(fit_stopping, attr),
                    unlabelled_ids=None if unlabelled is None else unlabelled[attr],
                    cache=featurizer_cache,
                    cache_key=featurizer_config_key(slot, self.spec.hyperparameters),
                )
                setattr(self, f"_{slot}", featurizer)
            results.append(prepare_features(featurizer, source, all_ids))
        sample, drug = results
        drug = drug if self._drug_featurizer is not None else None
        return PredictorInput(
            response,
            sample=sample,
            drug=drug,
            stopping=None if early_stopping is None else PredictorInput(early_stopping, sample=sample, drug=drug),
            training_context=training_context or TrainingContext(),
            unlabelled=(
                UnlabelledEntities(predictor_unlabelled["sample_ids"], predictor_unlabelled["drug_ids"])
                if to_predictor
                else None
            ),
        )

    def predict(self, dataset: Dataset, scope: SelectionMask, *, n_jobs: int = 1) -> np.ndarray:
        """Predict original-unit responses in scope order, preserving missing positions.

        Pairs with missing features get NaN predictions. A model that requires an accelerator raises
        ``DrEvalError`` when torch finds none, and one that has not been trained or loaded raises
        :class:`~drevalpy.errors.NotFittedError`. A transductive model raises
        :class:`~drevalpy.errors.TransductiveScopeError` for a pair whose sample or drug its fit did not see.
        The predictions run under :func:`~drevalpy._utils.n_jobs.cpu_limits`, as :meth:`train` does.

        :param dataset: Response matrix and raw features.
        :param scope: Requested response positions, including unobserved responses.
        :param n_jobs: Number of threads the prediction may use; ``-1`` uses all CPUs. It does not change the
            predictions beyond the last bits of a multithreaded sum.
        :returns: One prediction or NaN per position.
        """
        with cpu_limits(n_jobs):
            return self._predict(dataset, scope)

    def _predict(self, dataset: Dataset, scope: SelectionMask) -> np.ndarray:
        """Run :meth:`predict` under the limit it set.

        :param dataset: Response matrix and raw features.
        :param scope: Requested response positions, including unobserved responses.
        :returns: One prediction or NaN per position.
        :raises ValueError: If the predictor returns anything but one value per pair.
        """
        ensure_available(self.spec.accelerator, self.name)
        if self.state == ModelState.EMPTY:
            return np.full(len(scope), np.nan)
        self._check_fitted()
        validate_fit_scopes(dataset, scope, None)
        if self.spec.drug_hyperparameters:
            return self._predict_drug_models(dataset, scope)
        if self._transductive_entities is not None:
            _check_seen_entities(self.name, dataset, scope, self._transductive_entities)
        predictor = self._fitted_predictor()
        response = ResponseTable.from_dataset(dataset, scope)
        sample_input, drug_input = self._feature_sources(dataset)
        if len(response) == 0:
            return np.empty(0, dtype=float)
        predictions = np.asarray(predictor.predict(self._predictor_input(response, sample_input, drug_input)))
        if predictions.shape != (len(response),):
            raise ValueError(
                f"Predictor {type(predictor).__name__} returned shape {predictions.shape}; "
                f"expected one value per requested response position ({len(response)},)"
            )
        return apply_response_transformation(
            self._fitted_response_transformation,
            predictions,
            groups=group_labels(self._fitted_response_transformation, dataset, response),
            inverse=True,
        )

    def _predict_drug_models(self, dataset: Dataset, scope: SelectionMask) -> np.ndarray:
        """Predict every pair of *scope* with the model of its drug, and NaN for a drug without one.

        :param dataset: Response matrix and raw features.
        :param scope: Requested response positions.
        :returns: One prediction or NaN per position, in the pair order of *scope*.
        """
        grid = np.full(scope.shape, np.nan)
        for column in np.flatnonzero(scope.mask.any(axis=0)):
            model = self._drug_models.get(str(dataset.drug_ids[column]))
            if model is not None:
                drug_scope = scope.of_drug(column)
                grid[drug_scope.pairs[:, 0], column] = model.predict(dataset, drug_scope)
        pairs = scope.pairs
        return grid[pairs[:, 0], pairs[:, 1]]

    def save(self, path: str | UPath) -> None:
        """Save the spec and the fitted components as one versioned archive.

        A model that has not been trained or loaded raises :class:`~drevalpy.errors.NotFittedError`.

        :param path: Saved model path; .zip is appended when needed.
        """
        from drevalpy.models._archive import save_archive

        save_archive(
            path,
            self.spec.dump(),
            {**self._fitted_components(), "response_transformation": self._response_transformation},
            measure=self._measure,
        )

    def _fitted_components(self) -> dict[str, Any]:
        """Return the fitted components by role, the inverse of :meth:`_restore`.

        :returns: The fitted featurizers, predictor and response transformation, and for a transductive model the
            entities it saw; for a model with drug hyperparameters, those of every drug model that fitted, under
            ``drug_models``.
        """
        if self.spec.drug_hyperparameters:
            self._check_fitted()
            fitted = {drug_id: model for drug_id, model in self._drug_models.items() if model.is_fitted()}
            return {"drug_models": {drug_id: model._fitted_components() for drug_id, model in fitted.items()}}
        components = {
            "sample_featurizer": self._sample_featurizer,
            "drug_featurizer": self._drug_featurizer,
            "predictor": self._fitted_predictor(),
            "fitted_response_transformation": self._fitted_response_transformation,
        }
        if self._transductive_entities is not None:
            components["transductive_entities"] = self._transductive_entities
        return components

    @classmethod
    def load(cls, path: str | UPath) -> DRPModel:
        """Restore a complete fitted model, including its response transformation.

        Custom featurizers and predictors must be registered as for training.

        .. warning::
           Saved models are unpickled with ``joblib``, which can execute arbitrary code. Load
           saved models only from trusted sources.

        :param path: Saved model archive path.
        :returns: The fitted model.
        :raises CorruptedSavedModelError: If the archive's spec or components are invalid.
        """
        from drevalpy.models._archive import CorruptedSavedModelError, load_archive

        spec_data, components, measure = load_archive(path)
        try:
            spec = ModelSpec.load(spec_data)
        except (KeyError, TypeError, ValueError) as exc:
            raise CorruptedSavedModelError(f"saved model spec is invalid: {exc}") from exc
        model = cls(spec, response_transformation=components.get("response_transformation"))
        model._restore(components, measure)
        return model

    def _restore(self, components: Mapping[str, Any], measure: str) -> None:
        """Take over fitted components, as :meth:`_fitted_components` returns them.

        :param components: Fitted components by role.
        :param measure: The response measure the model was trained on.
        :raises CorruptedSavedModelError: If *components* hold no fitted predictor, or no drug model for a model with
            drug hyperparameters.
        """
        from drevalpy.models._archive import CorruptedSavedModelError

        if self.spec.drug_hyperparameters:
            if not components.get("drug_models"):
                raise CorruptedSavedModelError("saved model has no fitted drug models")
            for drug_id, parts in components["drug_models"].items():
                model = DRPModel(self.spec.for_drug(drug_id), response_transformation=self._response_transformation)
                model._restore(parts, measure)
                self._drug_models[drug_id] = model
        else:
            if components.get("predictor") is None:
                raise CorruptedSavedModelError("saved model has no fitted predictor")
            self._sample_featurizer = components.get("sample_featurizer")
            self._drug_featurizer = components.get("drug_featurizer")
            self._predictor = components["predictor"]
            self._fitted_response_transformation = components.get("fitted_response_transformation")
            self._transductive_entities = components.get("transductive_entities")
        self._measure = measure
        self.state = ModelState.FITTED


def _whole_scope_pairs(
    spec: ModelSpec,
    dataset: Dataset,
    scope: SelectionMask,
    early_stopping_scope: SelectionMask | None,
    sides: tuple[tuple[str, Featurizer | None, FeatureSource | None], ...],
    featurizer_cache: FeaturizerFitCache | None,
) -> tuple[ResponseTable, ResponseTable | None]:
    """Return the usable pairs of the whole scopes, which the featurizers of a drug model fit on.

    They are the same for every drug model of a run with the same featurizer values, so *featurizer_cache* selects
    them once per process.

    :param spec: Spec of the drug's model.
    :param dataset: Response matrix and raw features.
    :param scope: Training positions of all drugs.
    :param early_stopping_scope: Early-stopping positions of all drugs, or ``None``.
    :param sides: ``(pair attribute, featurizer, source)`` per side, as :func:`usable_pairs` takes them.
    :param featurizer_cache: Run-scoped cache of featurizer fits, or ``None`` to select the pairs every time.
    :returns: The usable training and early-stopping pairs.
    """

    def select() -> tuple[ResponseTable, ResponseTable | None]:
        stopping = (
            None
            if early_stopping_scope is None
            else ResponseTable.from_dataset(dataset, early_stopping_scope, observed_only=True)
        )
        return usable_pairs(ResponseTable.from_dataset(dataset, scope, observed_only=True), stopping, sides)

    if featurizer_cache is None:
        return select()
    values = spec.hyperparameters
    return featurizer_cache.fit_pairs(
        "".join(featurizer_config_key(slot, values) for slot in _featurizer_slots(spec)), select
    )


def _keep_usable_entities(
    output: ResponseTable,
    stopping: ResponseTable | None,
    fit_pairs: tuple[ResponseTable, ResponseTable | None],
    sides: tuple[tuple[str, Featurizer | None, FeatureSource | None], ...],
) -> tuple[ResponseTable, ResponseTable | None]:
    """Keep the pairs of a drug whose entities appear in the usable whole-scope pairs of a featurizer's side.

    :param output: The drug's transformed training pairs.
    :param stopping: The drug's transformed early-stopping pairs, or ``None``.
    :param fit_pairs: The usable whole-scope training and early-stopping pairs from :func:`usable_pairs`.
    :param sides: ``(pair attribute, featurizer, source)`` per side, as :func:`usable_pairs` takes them.
    :returns: The drug's usable training and early-stopping pairs with an observed transformed response.
    """
    keep = ~np.isnan(output.response)
    keep_stopping = None if stopping is None else ~np.isnan(stopping.response)
    for attr, featurizer, source in sides:
        if featurizer is None or source is None:
            continue
        usable = _labelled_ids(attr, *fit_pairs)
        keep &= entity_isin(getattr(output, attr), usable)
        if keep_stopping is not None and stopping is not None:
            keep_stopping &= entity_isin(getattr(stopping, attr), usable)
    return output[keep], None if stopping is None else stopping[keep_stopping]


def _labelled_ids(attr: str, train: ResponseTable, stopping: ResponseTable | None) -> np.ndarray:
    """Return one side of the training and stopping pairs in input order."""
    ids = getattr(train, attr)
    return ids if stopping is None else np.concatenate([ids, getattr(stopping, attr)])


def _unlabelled_entities(
    spec: ModelSpec,
    dataset: Dataset,
    unlabelled_scope: SelectionMask | None,
    fit_pairs: tuple[ResponseTable, ResponseTable | None],
    sides: tuple[tuple[str, Featurizer | None, FeatureSource | None], ...],
    featurizer_cache: FeaturizerFitCache | None,
) -> dict[str, np.ndarray]:
    """Return the usable unlabelled entities of a transductive fit, by pair attribute.

    They are the entities with a position in *unlabelled_scope* and in none of *fit_pairs*, in dataset order, kept when
    the side's featurizer finds them usable. Only the scope's mask is read, never a response. They are the same for
    every drug model of a run with the same featurizer values, so *featurizer_cache* selects them once per process.

    :param spec: Spec of the model.
    :param dataset: Response matrix and raw features.
    :param unlabelled_scope: Positions the model will predict, or ``None`` for none.
    :param fit_pairs: The usable training and early-stopping pairs of the whole scope.
    :param sides: ``(pair attribute, featurizer, source)`` per side, as :func:`usable_pairs` takes them.
    :param featurizer_cache: Run-scoped cache of featurizer fits, or ``None`` to select the entities every time.
    :returns: Unlabelled entity IDs under ``sample_ids`` and ``drug_ids``; empty without a scope.
    """

    def select() -> dict[str, np.ndarray]:
        if unlabelled_scope is None:
            return {"sample_ids": dataset.sample_ids[:0], "drug_ids": dataset.drug_ids[:0]}
        entities = {}
        for attr, featurizer, source in sides:
            ids = dataset.sample_ids if attr == "sample_ids" else dataset.drug_ids
            candidates = ids[unlabelled_scope.mask.any(axis=1 if attr == "sample_ids" else 0)]
            labelled = _labelled_ids(attr, *fit_pairs)
            candidates = candidates[~entity_isin(candidates, labelled)]
            if featurizer is not None and source is not None and len(candidates):
                candidates = candidates[featurizer.valid_mask(source, candidates)]
            entities[attr] = candidates
        return entities

    if featurizer_cache is None:
        return select()
    values = spec.hyperparameters
    return featurizer_cache.fit_pairs(
        "unlabelled:" + "".join(featurizer_config_key(slot, values) for slot in _featurizer_slots(spec)), select
    )


def _seen_entities(
    spec: ModelSpec,
    dataset: Dataset,
    scopes: tuple[SelectionMask | None, ...],
    predictor: Predictor,
) -> dict[Side, np.ndarray]:
    """Return the entities a transductive fit saw, on each side whose component is transductive.

    An entity is seen when it has a position in one of *scopes*, whether or not its features are usable, so a seen
    entity without features still gets a NaN prediction rather than an error. A transductive predictor sees both
    sides; a transductive featurizer its own.

    :param spec: Spec of the model.
    :param dataset: Response matrix and raw features.
    :param scopes: The training, early-stopping and unlabelled scopes of the whole fit, ``None`` where absent.
    :param predictor: The predictor of the fit.
    :returns: Seen entity IDs by side.
    """
    roots = spec.config.featurizers()
    sides = [
        side
        for side in Side
        if predictor.transductive
        or (side in roots and any(leaf.featurizer_class.transductive for leaf in roots[side].leaves()))
    ]
    seen = np.zeros(dataset.response_matrix.shape, dtype=bool)
    for part in scopes:
        if part is not None:
            seen |= part.mask
    return {
        side: dataset.sample_ids[seen.any(axis=1)] if side is Side.SAMPLE else dataset.drug_ids[seen.any(axis=0)]
        for side in sides
    }


def _check_seen_entities(name: str, dataset: Dataset, scope: SelectionMask, seen: Mapping[Side, np.ndarray]) -> None:
    """Raise unless every sample and drug of *scope* was seen by the transductive fit, on the sides it records.

    :param name: Model name, for the message.
    :param dataset: Response matrix and raw features.
    :param scope: Requested response positions.
    :param seen: Seen entity IDs by side, from :func:`_seen_entities`.
    :raises TransductiveScopeError: If a requested entity of a recorded side was not seen.
    """
    for side, ids in seen.items():
        requested = (
            dataset.sample_ids[scope.mask.any(axis=1)]
            if side is Side.SAMPLE
            else dataset.drug_ids[scope.mask.any(axis=0)]
        )
        unseen = requested[~entity_isin(requested, ids)]
        if len(unseen):
            shown = ", ".join(map(str, unseen[:5])) + (", ..." if len(unseen) > 5 else "")
            raise TransductiveScopeError(
                f"{name} is transductive and was not fitted with {len(unseen)} {side}(s) it is asked to predict: "
                f"{shown}. Fit it with an unlabelled_scope that holds the pairs to predict."
            )


def _pair_positions(dataset: Dataset, data: PredictorInput, valid: np.ndarray) -> np.ndarray:
    """Map the filtered predictor input back to response positions, even after pair shuffling."""
    import pandas as pd

    rows = pd.Index(dataset.sample_ids).get_indexer(data.sample_ids[valid])
    cols = pd.Index(dataset.drug_ids).get_indexer(data.drug_ids[valid])
    return np.ravel_multi_index((rows, cols), dataset.response_matrix.shape)


def fit_drug_model(
    spec: ModelSpec,
    dataset: Dataset,
    scope: SelectionMask,
    early_stopping_scope: SelectionMask | None,
    drug_id: str,
    *,
    response_transformation: ResponseTransformer | None,
    featurizer_cache: FeaturizerFitCache | None,
    seed: int,
    unlabelled_scope: SelectionMask | None = None,
    model_checkpoint_dir: str | UPath | None = None,
    n_jobs: int = 1,
    record_positions: bool = False,
) -> DRPModel:
    """Fit the model of one drug, with featurizers fitted on the whole of *scope* and the rest on the drug's pairs.

    The one way a drug of a model with drug hyperparameters is fitted, by the final fit and by every tuning trial. A
    module function, so a worker process of :func:`run_per_drug` can unpickle it. Every RNG is seeded with *seed*
    between the featurizer fits and the predictor fit: a featurizer fit that misses *featurizer_cache* reseeds the
    RNGs and a hit does not, so without it the predictor would draw different numbers depending on which drug or
    trial happened to fit the featurizer first.

    :param spec: Spec of the drug's model or of the whole model; its drug hyperparameters, if any, are applied.
    :param dataset: Response matrix and raw features.
    :param scope: Training positions of all drugs: the featurizers fit on their usable entities.
    :param early_stopping_scope: Early-stopping positions of all drugs, or ``None``.
    :param drug_id: The drug.
    :param response_transformation: Unfitted response transformation, cloned by the drug's model.
    :param featurizer_cache: Run-scoped cache of featurizer fits, or ``None`` to fit every time.
    :param seed: Seed of the predictor fit.
    :param unlabelled_scope: Positions of all drugs the model will predict, which a transductive model sees; the same
        for every drug and trial of a run, like *scope*.
    :param model_checkpoint_dir: Directory the drug models share; the single-drug predictor gives each drug its own
        below it. ``None`` uses a temporary directory.
    :param n_jobs: Worker processes the predictor fits in.
    :param record_positions: Return the labelled predictor input positions to the parent model.
    :returns: The drug's fitted model.
    """
    model = DRPModel(spec.for_drug(drug_id), response_transformation=response_transformation)
    if record_positions:
        model._fit_positions = []
    model._train(
        dataset,
        scope,
        early_stopping_scope,
        unlabelled_scope,
        model_checkpoint_dir=model_checkpoint_dir,
        n_jobs=n_jobs,
        drug_id=drug_id,
        featurizer_cache=featurizer_cache,
        predictor_seed=seed,
    )
    return model


def _fit_listed_drug_model(
    spec: ModelSpec,
    dataset: Dataset,
    scope: SelectionMask,
    early_stopping_scope: SelectionMask | None,
    unlabelled_scope: SelectionMask | None,
    response_transformation: ResponseTransformer | None,
    featurizer_cache: FeaturizerFitCache,
    checkpoint_dir: UPath,
    record_positions: bool,
    drug_id: str,
    seed: int,
) -> DRPModel:
    """Call :func:`fit_drug_model` the way :func:`run_per_drug` calls its function, with the drug's seed as the task.

    A fitted drug model is returned without its fitted featurizers, which *featurizer_cache* holds:
    :meth:`DRPModel._fit_drug_models` sets them again from it, so the drugs that share a fit share one featurizer
    object rather than each bringing a copy back from its worker (a PCA of the whole transcriptome is tens of MB).
    """
    model = fit_drug_model(
        spec,
        dataset,
        scope,
        early_stopping_scope,
        drug_id,
        response_transformation=response_transformation,
        featurizer_cache=featurizer_cache,
        seed=seed,
        unlabelled_scope=unlabelled_scope,
        model_checkpoint_dir=checkpoint_dir,
        record_positions=record_positions,
    )
    if model.is_fitted():
        for slot in _featurizer_slots(spec):
            setattr(model, f"_{slot}", None)
    return model
