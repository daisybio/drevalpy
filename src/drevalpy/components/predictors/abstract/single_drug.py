"""Base class for predictors that fit one model per drug.

A single-drug predictor reads no drug features and keeps one fitted model per drug. Subclasses
implement two hooks on an input holding one drug's pairs: ``_fit_drug`` returns the fitted model
(or ``None`` to skip the drug) and ``_predict_drug`` scores that drug's pairs. The base routes
the pairs by drug, gives each drug its own checkpoint directory, fits the drugs in
``data.training_context.n_jobs`` worker processes, seeds every drug from the run seed and its
ID, and predicts NaN for the pairs of a drug it has no model for. Each drug's fit logs its epochs
in the drug's scope, and a worker's log lines and W&B rows reach the parent's handlers and run
(see :mod:`drevalpy.execution._training_log`). The ``drevalpy.execution`` imports are inside the
functions: that package imports the tuning, which imports this module.

A drug's input keeps only the sample and drug rows its pairs and early-stopping pairs use, so
what is sent to a worker grows with the drug's pairs rather than with the whole entity table.

The built-in single-drug predictors run on the CPU. Many drugs are fitted in parallel (tens of
worker processes on a cluster, against a few GPUs), and each of their fits is short, so moving
every small fit to an accelerator costs more than it saves. They are registered without an
``accelerator=`` level, so ``drevalpy describe`` reports ``none``, and their torch fits ask for a
device at that registered level, which stays the CPU for ``NONE``
(:func:`drevalpy._utils.accelerator.select_device`). A plugin whose per-drug fit gains from an
accelerator, such as a tabular foundation model, registers with ``accelerator="optional"`` or
``"required"`` and picks its device itself.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import pickle
import random
import tempfile
from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import numpy as np
from upath import UPath

from drevalpy._utils.seed import keyed_seed, seed_everything
from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.types.data.feature_block import FeaturizerOutput
from drevalpy.types.data.predictor_input import PredictorInput, UnlabelledEntities
from drevalpy.types.data.training_context import TrainingContext
from drevalpy.types.enums import ModelScope

if TYPE_CHECKING:
    from drevalpy.execution._training_log import WorkerOutput

_Task = TypeVar("_Task")
_Result = TypeVar("_Result")


class SingleDrugPredictor(Predictor):
    """Fit and score one model per drug through ``_fit_drug`` and ``_predict_drug``."""

    drug_inputs: ClassVar[Inputs] = Inputs.none()
    scope: ClassVar[ModelScope] = ModelScope.SINGLE_DRUG

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the predictor without per-drug models.

        :param hyperparameters: Optional hyperparameter overrides, passed to the base class.
        """
        super().__init__(hyperparameters)
        self._models: dict[str, Any] = {}

    def _fit(self, data: PredictorInput) -> None:
        """Fit one model per drug of *data*, in ``data.training_context.n_jobs`` worker processes.

        Errors from ``_fit_drug`` propagate; one failing drug fails the whole fit.

        :param data: Training input.
        """
        tasks = [(drug_id, _drug_input(data, drug_id, mask)) for drug_id, mask in _drug_masks(data)]
        fitted = run_per_drug(self._fit_drug, tasks, data.training_context.n_jobs)
        self._models = {drug_id: model for drug_id, model in fitted.items() if model is not None}

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Score every pair with the model of its drug.

        :param data: Pairs to score.
        :returns: One prediction per pair; NaN for pairs of drugs without a model.
        """
        predictions = np.full(len(data), np.nan, dtype=np.float64)
        for drug_id, mask in _drug_masks(data):
            model = self._models.get(drug_id)
            if model is not None:
                drug_predictions = self._predict_drug(drug_id, model, _drug_input(data, drug_id, mask))
                predictions[mask] = np.asarray(drug_predictions, dtype=np.float64).ravel()
        return predictions

    @abstractmethod
    def _fit_drug(self, drug_id: str, data: PredictorInput) -> Any | None:
        """Fit the model of one drug.

        Runs in a worker process when ``n_jobs`` is above 1, so it must return the model rather
        than store it on ``self``, and must not start processes of its own.

        :param drug_id: Drug whose pairs *data* holds.
        :param data: The drug's training pairs, with a checkpoint directory of its own in
            ``data.training_context``.
        :returns: The fitted model, or ``None`` to leave the drug without a model.
        """

    @abstractmethod
    def _predict_drug(self, drug_id: str, model: Any, data: PredictorInput) -> np.ndarray:
        """Score the pairs of one drug.

        :param drug_id: Drug whose pairs *data* holds.
        :param model: What ``_fit_drug`` returned for the drug.
        :param data: The drug's pairs to score.
        :returns: One prediction per pair of *data*.
        """


def _checkpoint_dir_for_drug(base_dir: UPath | str, drug_id: str) -> UPath:
    """Return a unique checkpoint directory for a given drug.

    Hashing keeps the segment filesystem-safe: drug ids come from the dataset and
    routinely contain ``/`` and other separators.

    :param base_dir: Base directory for checkpoints.
    :param drug_id: Drug identifier to hash.
    :returns: Path to the drug-specific checkpoint directory.
    """
    digest = hashlib.sha256(drug_id.encode()).hexdigest()[:16]
    return UPath(base_dir) / f"drug_{digest}"


def _drug_masks(data: PredictorInput) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(drug_id, pair_mask)`` for each drug of *data*, in sorted drug order.

    :param data: Model input to route.
    :yields: Drug identifier and boolean mask over the pairs.
    """
    keys = np.asarray(data.drug_ids, dtype=str)
    for drug_id in np.unique(keys):
        yield str(drug_id), keys == drug_id


def _drug_input(data: PredictorInput, drug_id: str, mask: np.ndarray) -> PredictorInput:
    """Cut the pairs of one drug out of *data*, with the drug's own single-process context.

    :param data: Input holding every drug.
    :param drug_id: Drug the pairs of *mask* belong to.
    :param mask: The drug's pairs.
    :returns: The drug's pairs and early-stopping pairs over entity tables reduced to the rows they use. A transductive
        fit keeps every sample row, and its unlabelled samples are those without a pair of the drug.
    """
    context = TrainingContext(
        checkpoint_dir=_checkpoint_dir_for_drug(data.training_context.checkpoint_dir, drug_id), n_jobs=1
    )
    sub_data = data[mask]
    stopping = sub_data.stopping
    if stopping is not None:
        own = stopping.drug_ids == drug_id
        stopping = stopping[own] if own.any() else None
    unlabelled = None
    if sub_data.unlabelled is None:
        sample = _keep_used_rows(
            sub_data.sample, sub_data.sample_pair_idx, None if stopping is None else stopping.sample_ids
        )
    else:
        # A transductive drug model keeps every sample row; those without a pair of this drug are its unlabelled ones.
        sample = sub_data.sample
        labelled = (
            sub_data.sample_ids if stopping is None else np.concatenate([sub_data.sample_ids, stopping.sample_ids])
        )
        unlabelled = UnlabelledEntities(
            sample.entity_ids[~np.isin(sample.entity_ids, labelled)], np.empty(0, dtype=sub_data.drug_ids.dtype)
        )
    drug = sub_data.drug
    if drug is not None and sub_data.drug_pair_idx is not None:
        drug = _keep_used_rows(drug, sub_data.drug_pair_idx, None if stopping is None else stopping.drug_ids)
    return replace(
        sub_data,
        sample=sample,
        drug=drug,
        stopping=None if stopping is None else replace(stopping, sample=sample, drug=drug),
        training_context=context,
        unlabelled=unlabelled,
    )


def _keep_used_rows(table: FeaturizerOutput, pair_idx: np.ndarray, extra_ids: np.ndarray | None) -> FeaturizerOutput:
    """Drop the entity rows that neither a pair nor an early-stopping pair uses.

    :param table: Entity table the pairs index into.
    :param pair_idx: Row of each pair in *table*.
    :param extra_ids: Further entities to keep, such as the early-stopping ones.
    :returns: The reduced entity table.
    """
    keep = np.zeros(len(table.entity_ids), dtype=bool)
    keep[pair_idx] = True
    if extra_ids is not None:
        keep |= np.isin(table.entity_ids, extra_ids)
    blocks = {name: replace(block, values=block.values[keep]) for name, block in table.blocks.items()}
    return FeaturizerOutput(table.entity_ids[keep], blocks)


def run_per_drug(
    fit_one: Callable[[str, _Task], _Result], tasks: list[tuple[str, _Task]], n_jobs: int
) -> dict[str, _Result]:
    """Run one task per drug, optionally in parallel worker processes.

    The one way drevalpy works through drugs in parallel, used by the single-drug predictors and by
    :mod:`drevalpy.models.drp_model` and :mod:`drevalpy.models.tuning.tune`. With several drugs, each
    is seeded from its id and a root seed drawn from the global RNG, and the global RNGs are reseeded
    from the root seed afterwards, so the results do not depend on ``n_jobs``; a lone drug runs in the
    calling process with the RNG state it finds. Workers run single-threaded, so a forest with
    ``n_jobs=-1`` or BLAS does not start one thread per CPU in each. An error for one drug is raised
    for the whole call. ``fit_one``, the tasks and the results must be picklable. ``fit_one`` is
    pickled once, to a file each worker loads once (:class:`_SharedTaskFunction`), since what it
    holds, such as the whole dataset of a drug model, would cost seconds per drug to send with every
    task. Every drug runs in
    its :func:`~drevalpy.execution._training_log.fit_scope`, and what a worker logs is replayed here,
    drug by drug in the order of *tasks*.

    :param fit_one: Called as ``fit_one(drug_id, task)``; returns the result of the drug, such as its fitted model.
    :param tasks: ``(drug_id, task)`` per drug.
    :param n_jobs: Number of worker processes; ``1`` runs in the calling process and ``-1`` uses all CPUs.
    :returns: The result per drug, in the order of ``tasks``.
    """
    from drevalpy.execution._tracking import active_run
    from drevalpy.execution._training_log import fit_scope, replay

    if len(tasks) <= 1:
        results = []
        for drug_id, task in tasks:
            with fit_scope(drug_id):
                results.append(fit_one(drug_id, task))
        return dict(zip((drug_id for drug_id, _ in tasks), results, strict=True))

    root_seed = random.getrandbits(32)
    if n_jobs == 1:
        results = [_fit_seeded(fit_one, keyed_seed(root_seed, drug_id), drug_id, task) for drug_id, task in tasks]
    else:
        import joblib

        rows, level = active_run() is not None, logging.getLogger("drevalpy").getEffectiveLevel()
        results = []
        with (
            _SharedTaskFunction.written(fit_one) as shared,
            joblib.parallel_config(backend="loky", inner_max_num_threads=1),
        ):
            for result, output in joblib.Parallel(n_jobs=n_jobs, return_as="generator")(
                joblib.delayed(_fit_in_worker)(shared, keyed_seed(root_seed, drug_id), drug_id, task, rows, level)
                for drug_id, task in tasks
            ):
                replay(output)
                results.append(result)
    seed_everything(root_seed)
    return dict(zip((drug_id for drug_id, _ in tasks), results, strict=True))


@dataclass(frozen=True)
class _SharedTaskFunction:
    """The task function of :func:`run_per_drug`, pickled to a file that each worker process loads once.

    Only the path is sent with a task; :func:`_load_task_function` keeps the function a worker loaded last, so the
    worker of a later call, which loky may reuse, loads that call's function anew.

    :param path: File holding the pickled task function.
    """

    path: str

    @classmethod
    @contextmanager
    def written(cls, fit_one: Callable[[str, _Task], _Result]) -> Iterator[_SharedTaskFunction]:
        """Pickle *fit_one* to a temporary file for the duration of the block.

        :param fit_one: Task function of :func:`run_per_drug`.
        :yields: The shared task function.
        """
        from joblib.externals import cloudpickle

        with tempfile.TemporaryDirectory(prefix="drevalpy-per-drug-") as directory:
            path = UPath(directory) / "task_function.pkl"
            with path.open("wb") as handle:
                cloudpickle.dump(fit_one, handle)
            yield cls(str(path))

    def __call__(self, drug_id: str, task: Any) -> Any:
        """Run the task of one drug with the loaded task function."""
        return _load_task_function(self.path)(drug_id, task)


@functools.lru_cache(maxsize=1)
def _load_task_function(path: str) -> Callable[[str, Any], Any]:
    """Load the task function at *path*, once per process for the latest path."""
    with UPath(path).open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - written by this run's run_per_drug


def _fit_seeded(fit_one: Callable[[str, _Task], _Result], seed: int, drug_id: str, task: _Task) -> _Result:
    """Seed every RNG, then run the task of one drug.

    :param fit_one: Task function of :func:`run_per_drug`.
    :param seed: Seed of this drug.
    :param drug_id: Drug to run.
    :param task: Its input.
    :returns: The result of the drug.
    """
    from drevalpy.execution._training_log import fit_scope

    seed_everything(seed)
    with fit_scope(drug_id):
        return fit_one(drug_id, task)


def _fit_in_worker(
    fit_one: Callable[[str, _Task], _Result], seed: int, drug_id: str, task: _Task, rows: bool, level: int
) -> tuple[_Result, WorkerOutput]:
    """Run the task of one drug in a worker process without nested parallelism, capturing what it logs.

    :param fit_one: Task function of :func:`run_per_drug`.
    :param seed: Seed of this drug.
    :param drug_id: Drug to run.
    :param task: Its input.
    :param rows: Whether to keep the W&B rows: the parent has an active run.
    :param level: Effective level of the parent's ``drevalpy`` logger.
    :returns: The result of the drug, and what it logged for the parent to replay.
    """
    import joblib
    import torch

    from drevalpy.execution._training_log import capture_worker_output

    torch.set_num_threads(1)
    with joblib.parallel_config(backend="sequential"), capture_worker_output(rows=rows, level=level) as output:
        result = _fit_seeded(fit_one, seed, drug_id, task)
    return result, output
