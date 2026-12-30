"""Final model: train one model on every usable pair of a dataset, for use on new data."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from drevalpy._utils.n_jobs import check_n_jobs
from drevalpy.data import CurveQuality
from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.data.splitters import observed_mask
from drevalpy.data.splitters._folds import validation_split
from drevalpy.data.splitters._lpo_seen import seen_folds, uses_training_support
from drevalpy.data.splitters._split import DEFAULT_SEED
from drevalpy.errors import InvalidInputError
from drevalpy.execution._fit import fit
from drevalpy.models.drp_model import DRPModel
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.models.tuning import Tuning
from drevalpy.models.tuning.tune import tunable_parameters
from drevalpy.registry.splitter import Validation, splitter_registry
from drevalpy.registry.splitter._groups import MODES, in_groups, pair_groups
from drevalpy.types import Fold, SelectionMask
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.enums import EarlyStopping

if TYPE_CHECKING:
    from drevalpy.models.response_transformation import ResponseTransformer

#: Fraction of the groups held out for tuning and early stopping, as the ``validation_ratio`` of a split.
VALIDATION_RATIO = 0.1


def _holdout_fold(
    dataset: Dataset, quality: CurveQuality, seed: int, split_mode: str, *, needs_validation: bool = True
) -> Fold:
    """Split all usable pairs into a training set and the validation slice a run would set aside.

    The slice is drawn as the inner validation set of a cross-validation fold of *split_mode* is: whole groups
    of the mode's cut (:attr:`~drevalpy.registry.splitter._groups.LeakageGroups.cut`), chosen by
    :func:`~drevalpy.data.splitters._folds.validation_split` over the groups that have a usable pair, as
    :func:`~drevalpy.data.splitters._folds.grouped_folds` does. LPOSeen also enforces training coverage.

    :param dataset: Dataset whose usable pairs are the final training set.
    :param quality: Curve-quality rule a pair must pass.
    :param seed: Root seed of the holdout draw.
    :param split_mode: Registered split mode whose groups the slice holds out whole.
    :param needs_validation: Whether LPOSeen must reserve pairs for tuning or early stopping.
    :returns: One fold with an empty test set, recording *split_mode*.
    :raises InvalidInputError: If there are too few usable groups for the requested split.
    """
    cut = MODES[Validation(splitter_registry.metadata(split_mode)["validation"])].cut
    if uses_training_support(split_mode):
        ratio = VALIDATION_RATIO if needs_validation else 0.0
        (fold,) = seen_folds(dataset, quality, n_splits=None, validation_ratio=ratio, random_state=seed)
        return replace(fold, split_mode=split_mode, random_state=seed)
    observed = observed_mask(dataset, quality)
    groups = pair_groups(dataset, cut)
    present = np.unique(groups[observed])
    if len(present) < 2:
        raise InvalidInputError(
            f"Dataset '{dataset.name}' has {len(present)} usable {MODES[cut].unit}; training needs at least 2."
        )
    train_idx, val_idx = validation_split(np.arange(len(present)), VALIDATION_RATIO, seed)
    val = SelectionMask(observed & in_groups(groups, present[val_idx]))
    train = SelectionMask(observed & in_groups(groups, present[train_idx]))
    nothing = SelectionMask(np.zeros(observed.shape, dtype=bool))
    return Fold(train, nothing, val, split_mode=split_mode, random_state=seed)


def final_model(
    model: ModelSpec | str,
    dataset: DatasetLike,
    *,
    tuning: Tuning | None = Tuning(),
    response_transformation: ResponseTransformer | None = None,
    quality: CurveQuality = CurveQuality(),
    seed: int = DEFAULT_SEED,
    n_jobs: int = 1,
    split_mode: str = "LPO",
) -> DRPModel:
    """Train a model on every usable pair of a dataset, for later use on new data.

    Unlike :func:`drevalpy.experiment` there is no test set. About 10% of the pairs is set aside as a
    validation slice, drawn as the inner validation set of a fold of *split_mode* is: random pairs under LPO, whole
    samples under LSO, whole drugs under LDO, whole tissues under LTO. Tuning, when enabled, scores on it. A model
    that stops early keeps a quarter of the slice's groups as its early-stopping set, and every other pair is a
    training pair. A single-drug model cannot be made for LDO, which holds out drugs it has no estimator for. A
    single-drug model fits one estimator per drug through its own routing. Save the result with
    :meth:`~drevalpy.models.DRPModel.save` and apply it with :meth:`~drevalpy.models.DRPModel.load`
    and :meth:`~drevalpy.models.DRPModel.predict`. The fitted response transformation is part of
    the saved model. A transductive model is refused: it must see the entities it will predict when it is fitted,
    and a final model is fitted before they are known.

    :param model: Model spec, or the zoo name or recipe of one.
    :param dataset: Dataset, or the name or ``.h5mu`` path of one, or several to concatenate.
    :param tuning: The hyperparameter search; ``None`` fits the recipe's own values.
    :param response_transformation: Optional unfitted response transformation, cloned for every fit. The normalization
        reference ``NaiveMeanEffectsPredictor`` is always fitted on the untransformed response.
    :param quality: Curve-quality rule a pair must pass to be used, as for :func:`drevalpy.experiment`.
    :param seed: Root seed of the validation slice, the tuning and the final fit.
    :param n_jobs: Number of CPUs the fit may use, during tuning and in the final fit; ``-1`` uses all CPUs. A
        single-drug model fits its per-drug models in that many single-threaded worker processes, every other model
        with that many threads. The model does not depend on it beyond the last bits of a multithreaded sum.
    :param split_mode: Registered split mode the model is meant for. The
        validation slice holds out whole groups of it, so tuning scores on groups the model did not train on. The
        default LPO holds out random pairs. LPOSeen keeps each observed source sample and drug in training.
        It reserves validation pairs only for a hyperparameter search or early stopping.
        An unregistered name raises ``UnknownNameError``.
    :returns: The fitted model.
    :raises InvalidInputError: If the model is transductive.
    """
    check_n_jobs(n_jobs)
    spec = resolve_model(model)
    if spec.transductive:
        raise InvalidInputError(
            f"{spec.name} is transductive ({', '.join(spec.transductive_components)}): it sees the samples and drugs "
            "it will predict when it is fitted, so it cannot be fitted as a final model for unknown new data. "
            "Evaluate it with drevalpy.experiment, or fit a DRPModel with the unlabelled_scope it will predict."
        )
    data = resolve_dataset(dataset)
    needs_validation = spec.early_stopping is not EarlyStopping.NONE or (
        tuning is not None and bool(tunable_parameters(spec))
    )
    fitted, _ = fit(
        spec,
        data,
        _holdout_fold(data, quality, seed, split_mode, needs_validation=needs_validation),
        tuning=tuning,
        seed=seed,
        response_transformation=response_transformation,
        n_jobs=n_jobs,
    )
    return fitted
