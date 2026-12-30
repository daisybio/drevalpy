"""Optuna hyperparameter tuning of one model on one fold.

An untuned run, an empty search space or one whose entries are all fixed returns the model spec itself without
Optuna. :func:`_tune` is the one tuning loop: each trial trains a fresh ``DRPModel`` on the training pairs it is given
and is scored on the validation pairs with every metric, and the study optimizes the chosen metric. A transductive
model sees the entities of the fold's validation scope when each trial is fitted (``_Search.unlabelled_scope``).

A multi-drug model is tuned once, on the whole fold. A single-drug model is tuned per drug: one study per drug, over the
entries of the search space that are not fixed, each trial scored on the drug's validation pairs alone, so the drugs
with many pairs do not choose the values of the others. A trial of a drug fits its featurizers on the usable entities of
the whole training scope and its response transformation and predictor on the drug's training pairs
(:func:`~drevalpy.models.drp_model.fit_drug_model`), and the featurizer fits of one run go through one
:class:`~drevalpy.models._featurizer_cache.FeaturizerFitCache`, so identical fits are done once across trials, drugs
and worker processes. A trial of a drug seeds its predictor fit from the drug's sampler seed and the trial number, so
its score does not depend on whether its featurizer fit came from the cache. Every study runs
``Tuning.n_trials`` trials, the first at the defaults of the space (a grid study, which tries every combination, needs
none), with a sampler seeded by :func:`~drevalpy._utils.seed.keyed_seed` from the sampler seed of the run and the drug
id. Where the spec being tuned overrides a value (``with_hyperparameters``), the override replaces the default
(:func:`~drevalpy.models.tuning.search_space.at_values`): a ``fixed`` entry keeps it in every trial and a tuned entry
starts there in trial 0. The studies run in ``n_jobs`` worker processes through
:func:`~drevalpy.components.predictors.abstract.single_drug.run_per_drug`, so the values of a drug depend neither on
the other drugs nor on ``n_jobs``. The best values of each drug become the drug hyperparameters of the spec
(:attr:`ModelSpec.drug_hyperparameters <drevalpy.models.spec.ModelSpec.drug_hyperparameters>`), and the final fit
fits every drug as a model of its own (:mod:`drevalpy.models.drp_model`).

A per-drug study draws a featurizer entry only from its ``grid`` and default
(:func:`~drevalpy.models.tuning.search_space.per_drug_space`), and logs a warning once per fold
for featurizer entries held at their defaults for lack of a grid and for more than
``MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS`` featurizer configurations. Multi-drug tuning drops the grids. A study whose
entries are all discrete, with at most ``Tuning.n_trials`` combinations, tries each once with a grid sampler instead of
TPE. A trial whose drawn values equal those of an earlier scored trial of its study returns that score without
training and records no second ``TrialResult``.

A drug that cannot be scored keeps the recipe's values and gets no drug hyperparameters: one without an observed
training or validation pair in the fold, and one on whose validation pairs no trial scored a finite value, such as a
correlation over fewer than two pairs. These drugs are logged as a warning. When every trial of a drug raises, the run
fails, as it does for a multi-drug model.
"""

from __future__ import annotations

import logging
import math
import random
import tempfile
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from upath import UPath

from drevalpy._utils.seed import keyed_seed
from drevalpy.components.hyperparameter_space import is_fixed
from drevalpy.components.predictors.abstract.single_drug import run_per_drug
from drevalpy.errors import DrEvalError
from drevalpy.evaluation._scoring import evaluate
from drevalpy.execution._tracking import Tracking, log_summary, require_tracking
from drevalpy.models._featurizer_cache import FeaturizerFitCache
from drevalpy.models.hyperparameters import PREDICTOR_SLOT
from drevalpy.models.spec import ModelSpec
from drevalpy.models.tuning.search_space import (
    MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS,
    at_values,
    default_params,
    draw,
    optuna_grid,
    per_drug_space,
    without_grids,
)
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.enums import ModelScope
from drevalpy.types.results.run import TrialResult

if TYPE_CHECKING:
    import optuna

    from drevalpy.models.response_transformation import ResponseTransformer
    from drevalpy.models.tuning import Tuning
    from drevalpy.models.tuning.search_space import PerDrugSpace
    from drevalpy.types.data.fold import Fold
    from drevalpy.types.data.selection_mask import SelectionMask

logger = logging.getLogger(__name__)


class TrialsFailedError(DrEvalError, RuntimeError):
    """Every hyperparameter trial raised, so tuning produced no information.

    Falling back to defaults here would report a tuning result for a run where
    nothing was tuned, and bury the real cause - a missing native library, a bad
    search space, a bug in the model - behind a later, unrelated traceback.
    """


def tunable_parameters(spec: ModelSpec) -> dict[str, Any]:
    """Return the search entries that can require validation scores.

    :param spec: Model spec before tuning.
    :returns: The hyperparameter space without fixed entries.
    """
    return {key: entry for key, entry in spec.hyperparameter_space.items() if not is_fixed(entry)}


def tune_spec(
    spec: ModelSpec,
    dataset: Dataset,
    fold: Fold,
    *,
    tuning: Tuning | None,
    seed: int,
    tracking: Tracking,
    response_transformation: ResponseTransformer | None = None,
    n_jobs: int = 1,
) -> tuple[ModelSpec, list[TrialResult]]:
    """Tune the model spec with Optuna using the prepared fold: once, or once per drug for a single-drug model.

    Raises ``ImportError`` if *tracking* has a project and ``wandb`` is not installed, and
    ``TrialsFailedError`` if every trial (of a drug) raised, so no tuning information was produced.

    :param spec: Named, unfitted model spec.
    :param dataset: Full dataset with all features.
    :param fold: Prepared fold with training, validation, and optional stopping masks.
    :param tuning: The search; ``None`` returns the recipe's values without Optuna.
    :param seed: Root seed of the run, which :meth:`Tuning.sampler_seed` turns into the seed of the Optuna sampler.
    :param tracking: W&B tracking of the fit; each trial gets a run of it, and ``Tracking()`` switches it off.
    :param response_transformation: Optional unfitted response transformation, cloned for every trial.
    :param n_jobs: CPUs of the search: worker processes a single-drug model is tuned in, one drug at a time per
        process, or the threads of any other model's trials.
    :returns: *spec* with the best values (*spec* itself when nothing is tuned or no trial scored), and one
        ``TrialResult`` per completed trial. For a single-drug model the best values are its drug hyperparameters.
    """
    if tuning is None or not spec.hyperparameter_space:
        return spec, []
    single_drug = spec.config.scope is ModelScope.SINGLE_DRUG
    if not single_drug and not tunable_parameters(spec):
        logger.info("Every hyperparameter of %s is fixed, so no trial is run", spec.name)
        return spec, []

    require_tracking(tracking.project)
    search = _Search(tuning, tracking, response_transformation, unlabelled_scope=fold.val)
    if single_drug:
        return _tune_per_drug(spec, dataset, fold, search, root_seed=tuning.sampler_seed(seed), n_jobs=n_jobs)
    best, trials = _tune(
        spec,
        dataset,
        fold,
        search,
        space=at_values(without_grids(spec.hyperparameter_space), spec.hyperparameters),
        sampler_seed=tuning.sampler_seed(seed),
        n_jobs=n_jobs,
    )
    if best is None:
        warnings.warn("Optuna tuning did not find a valid configuration; using defaults.", stacklevel=2)
        return spec, trials
    return spec.with_hyperparameters(best), trials


@dataclass(frozen=True)
class _Search:
    """What every trial of a run shares: the search, tracking, response transformation and featurizer fit cache.

    ``unlabelled_scope`` is the validation scope of the whole fold, whose entities a transductive trial sees when
    fitted. A per-drug study cuts ``fold.val`` down to its drug for scoring, but its trials fit their featurizers on
    the whole fold through the run's one fit cache, so they see the whole fold's validation entities.
    """

    tuning: Tuning
    tracking: Tracking
    response_transformation: ResponseTransformer | None
    featurizer_cache: FeaturizerFitCache | None = None
    unlabelled_scope: SelectionMask | None = None


def _tune_per_drug(
    spec: ModelSpec, dataset: Dataset, fold: Fold, search: _Search, *, root_seed: int, n_jobs: int
) -> tuple[ModelSpec, list[TrialResult]]:
    """Tune a single-drug model in one study per drug that has training and validation pairs.

    :param spec: Single-drug model spec.
    :param dataset: Full dataset with all features.
    :param fold: Prepared fold.
    :param search: The search, tracking and response transformation of the run.
    :param root_seed: Sampler seed of the run, from which each drug's sampler seed is derived.
    :param n_jobs: Worker processes the studies run in.
    :returns: *spec* with the best values of every tuned drug as its drug hyperparameters, and the trials of all drugs.
    """
    non_fixed_space = at_values(tunable_parameters(spec), spec.hyperparameters)
    if not non_fixed_space:
        return spec, []
    per_drug = per_drug_space(non_fixed_space)
    space = per_drug.space
    _warn_about_featurizer_space(per_drug)
    observed = ~np.isnan(dataset.response_matrix)
    scored = (fold.train.mask & observed).any(axis=0) & (fold.val.mask & observed).any(axis=0)
    tasks = [
        (str(dataset.drug_ids[column]), replace(fold, val=fold.val.of_drug(column)))
        for column in np.flatnonzero(scored)
    ]
    with tempfile.TemporaryDirectory(prefix="drevalpy-featurizer-fits-") as cache_dir:
        cache = FeaturizerFitCache(UPath(cache_dir), random.getrandbits(32))
        tune_one = partial(
            _tune_drug, spec, dataset, search=replace(search, featurizer_cache=cache), space=space, root_seed=root_seed
        )
        results = run_per_drug(tune_one, tasks, n_jobs)
    best = {drug_id: values for drug_id, (values, _) in results.items() if values is not None}
    fitted = dataset.drug_ids[(fold.train_val.mask & observed).any(axis=0)]
    untuned = sorted(str(drug_id) for drug_id in fitted if str(drug_id) not in best)
    if untuned:
        logger.warning(
            "%d of %d drugs keep the recipe's hyperparameters, since no trial could score their validation pairs: %s",
            len(untuned),
            len(fitted),
            ", ".join(untuned),
        )
    trials = [trial for _, drug_trials in results.values() for trial in drug_trials]
    return spec.with_drug_hyperparameters(best), trials


def _warn_about_featurizer_space(per_drug: PerDrugSpace) -> None:
    """Warn once when the featurizer entries of a per-drug space are held back or too many to fit per fold.

    :param per_drug: The narrowed space of the run.
    """
    if per_drug.continuous_keys:
        logger.warning(
            "Per-drug tuning keeps the featurizer entries without a grid at their defaults: %s. Give them a 'grid' "
            "to tune them per drug.",
            ", ".join(per_drug.continuous_keys),
        )
    if per_drug.n_configurations > MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS:
        longest = sorted(
            (key for key in per_drug.space if not key.startswith(f"{PREDICTOR_SLOT}.")),
            key=lambda key: -_n_values(per_drug.space[key]),
        )[:3]
        logger.warning(
            "Per-drug tuning has %d featurizer configurations, more than %d, and each may cost one featurizer fit per "
            "fold. The longest entries are: %s",
            per_drug.n_configurations,
            MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS,
            ", ".join(f"{key} ({_n_values(per_drug.space[key])})" for key in longest),
        )


def _n_values(spec: Mapping[str, Any]) -> int:
    """Return the number of values a featurizer entry of a per-drug space draws from."""
    return len(spec["grid"]) if "grid" in spec else len(spec.get("choices", [1]))


def _tune_drug(
    spec: ModelSpec,
    dataset: Dataset,
    drug_id: str,
    fold: Fold,
    *,
    search: _Search,
    space: Mapping[str, Any],
    root_seed: int,
) -> tuple[dict[str, Any] | None, list[TrialResult]]:
    """Run the study of one drug, in the calling process or a worker of :func:`run_per_drug`.

    :param spec: Single-drug model spec.
    :param dataset: Full dataset with all features.
    :param drug_id: The drug.
    :param fold: The fold with its validation pairs cut down to the drug's; the training and early-stopping scopes
        stay whole.
    :param search: The search, tracking and response transformation of the run; the drug's trials are tracked under
        a run name and config that add the drug.
    :param space: The entries of the search space that are not fixed.
    :param root_seed: Sampler seed of the run.
    :returns: What :func:`_tune` returns for the drug.
    """
    tracking = search.tracking
    tracking = replace(tracking, name=f"{tracking.name}_{drug_id}", config={**tracking.config, "drug_id": drug_id})
    return _tune(
        spec.for_drug(drug_id),
        dataset,
        fold,
        replace(search, tracking=tracking),
        space=space,
        sampler_seed=keyed_seed(root_seed, drug_id),
        n_jobs=1,
        drug_id=drug_id,
    )


def _tune(
    spec: ModelSpec,
    dataset: Dataset,
    fold: Fold,
    search: _Search,
    *,
    space: Mapping[str, Any],
    sampler_seed: int,
    n_jobs: int,
    drug_id: str | None = None,
) -> tuple[dict[str, Any] | None, list[TrialResult]]:
    """Tune *spec* on the training pairs of *fold*, scored on its validation pairs.

    ``TrialsFailedError`` is raised as :func:`_report_trial_failures` raises it.

    :param spec: Named, unfitted model spec.
    :param dataset: Full dataset with all features.
    :param fold: Training, validation and optional stopping pairs: the whole fold, or, with a *drug_id*, the fold with
        the validation pairs of that drug.
    :param search: The search, the W&B tracking (each trial gets a run of it) and the response transformation (cloned
        for every trial).
    :param space: The search space the trials draw from.
    :param sampler_seed: Seed of the Optuna sampler.
    :param n_jobs: CPUs of every trial: worker processes of a single-drug predictor, threads of any other.
    :param drug_id: The drug whose pairs *fold* holds, recorded in the trials; ``None`` for the whole fold.
    :returns: The values of the best trial (``None`` when no trial scored), and one ``TrialResult`` per completed trial.
    """
    tuning, tracking = search.tuning, search.tracking
    ground_truth = ResponseTable.from_dataset(dataset, fold.val).response
    trials: list[TrialResult] = []
    failures: list[Exception] = []
    scores: dict[str, float] = {}

    def objective(trial: optuna.Trial) -> float:
        from drevalpy.models.drp_model import DRPModel, fit_drug_model

        drawn = draw(trial, space)
        key = repr(sorted(drawn.items()))
        if key in scores:
            return scores[key]
        trial_spec = spec.with_hyperparameters(drawn)
        try:
            with tracking.trial(trial.number, drawn):
                if drug_id is None:
                    model = DRPModel(trial_spec, response_transformation=search.response_transformation)
                    model.train(
                        dataset,
                        fold.train,
                        early_stopping_scope=fold.stopping,
                        unlabelled_scope=search.unlabelled_scope,
                        n_jobs=n_jobs,
                    )
                else:
                    model = fit_drug_model(
                        trial_spec,
                        dataset,
                        fold.train,
                        fold.stopping,
                        drug_id,
                        response_transformation=search.response_transformation,
                        featurizer_cache=search.featurizer_cache,
                        seed=keyed_seed(sampler_seed, f"trial {trial.number}"),
                        unlabelled_scope=search.unlabelled_scope,
                        n_jobs=n_jobs,
                    )
                predictions = model.predict(dataset, fold.val, n_jobs=n_jobs)
                metrics = evaluate(predictions, ground_truth)
                log_summary(
                    {
                        "tuning_metric": metrics.get(tuning.metric, float("nan")),
                        **{f"val_{k}": v for k, v in metrics.items()},
                    }
                )
        except Exception as exc:
            # Returning NaN rather than re-raising keeps the study running, so a
            # search space with a few invalid corners still tunes. Whether the
            # whole run was a fault is decided once, in _report_trial_failures.
            failures.append(exc)
            logger.exception("Optuna trial %d failed", trial.number)
            return float("nan")

        if metrics:
            trials.append(TrialResult(drawn, metrics, tuning.metric.value, predictions, drug_id))
        target = metrics.get(tuning.metric, float("nan"))
        if not np.isfinite(target):
            return float("nan")
        scores[key] = target
        return target

    study = _run_study(objective, tuning, sampler_seed, drug_id, space)
    _report_trial_failures(study, failures, drug_id)
    return _best_values(study, space), trials


def _run_study(
    objective: Callable[[optuna.Trial], float],
    tuning: Tuning,
    sampler_seed: int,
    drug_id: str | None,
    space: Mapping[str, Any],
) -> optuna.Study:
    """Run a seeded study in the direction of the metric: TPE, or a grid when *space* is small and discrete.

    When every entry of *space* is discrete (:func:`~drevalpy.models.tuning.search_space.optuna_grid`) and the grid has
    at most ``tuning.n_trials`` combinations, the study tries each once with ``optuna.samplers.GridSampler``, which
    stops it when the grid is exhausted.

    Each scored trial is logged at INFO by drevalpy rather than by Optuna, whose own INFO lines are held back
    during the study, so the trials honour the ``drevalpy`` log level and format.

    :param objective: Function Optuna calls once per trial; it returns the score.
    :param tuning: The search: its metric and number of trials.
    :param sampler_seed: Seed of the Optuna sampler.
    :param drug_id: The drug the study tunes, named in the trial lines; ``None`` for a multi-drug model.
    :param space: The search space the objective draws from.
    :returns: Completed Optuna study.
    """
    import optuna

    direction = "minimize" if tuning.metric.direction == "min" else "maximize"
    of_drug = "" if drug_id is None else f" of drug {drug_id}"
    grid = optuna_grid(space)
    sampler: optuna.samplers.BaseSampler
    default_first = True
    n_combinations = math.prod(len(values) for values in grid.values()) if grid else 0
    if grid and n_combinations <= tuning.n_trials:
        logger.info("The search space%s has %d combinations: trying each once", of_drug, n_combinations)
        sampler = optuna.samplers.GridSampler(grid, seed=sampler_seed)
        default_first = False  # the grid holds the defaults
    else:
        sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    study = optuna.create_study(direction=direction, sampler=sampler)
    if default_first:
        defaults = default_params(space)
        if defaults is None:
            logger.warning("A default of the search space%s is not drawable: trial 0 is not the defaults", of_drug)
        elif defaults:
            study.enqueue_trial(defaults)

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            best = study.best_trial
            values = (tuning.metric.value, trial.value, best.value, best.number)
            logger.info("Trial %d%s: %s %.4f (best %.4f, trial %d)", trial.number, of_drug, *values)

    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(max(verbosity, optuna.logging.WARNING))
    try:
        study.optimize(objective, n_trials=tuning.n_trials, callbacks=[log_trial])
    finally:
        optuna.logging.set_verbosity(verbosity)
    return study


def _report_trial_failures(study: optuna.Study, failures: list[Exception], drug_id: str | None) -> None:
    """Raise when no trial survived; warn when only some did.

    :param study: Completed Optuna study, used for the number of trials actually run.
    :param failures: Exceptions raised by the failed trials, in order.
    :param drug_id: The drug the study tuned, named in the messages; ``None`` for a multi-drug model.
    :raises TrialsFailedError: Raised when every trial raised, chaining the first
        exception so the original cause heads the traceback.
    """
    if not failures:
        return

    total = len(study.trials)
    of_drug = "" if drug_id is None else f" of drug {drug_id}"
    if len(failures) < total:
        logger.warning(
            "%d of %d hyperparameter trials%s failed; tuning used the %d that survived",
            len(failures),
            total,
            of_drug,
            total - len(failures),
        )
        return

    msg = f"All {total} hyperparameter trials{of_drug} failed with {type(failures[0]).__name__}: {failures[0]}"
    raise TrialsFailedError(msg) from failures[0]


def _best_values(study: optuna.Study, space: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the values of the best trial, or ``None`` when no trial scored.

    :param study: Completed Optuna study.
    :param space: The search space its trials drew from.
    :returns: The values the best trial trained with.
    """
    from optuna.trial import FixedTrial

    try:
        best_trial = study.best_trial
    except ValueError:
        return None
    if best_trial.value is None or not np.isfinite(best_trial.value):
        return None
    # ``best_trial.params`` holds what Optuna sampled (a ``pow2`` exponent), not what
    # the trials trained with; replaying it through the draw code decodes it identically.
    return draw(FixedTrial(best_trial.params), space)
