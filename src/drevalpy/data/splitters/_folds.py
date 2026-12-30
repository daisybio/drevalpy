"""Shared fold construction for the built-in splitters.

The modes differ only in *what* they hold out - the leakage groups of
:func:`~drevalpy.registry.splitter._groups.pair_groups`: source samples, drugs, tissues,
studies or (source sample, drug) pairs - so the observation mask, the train/validation/test
partition over the groups (k-fold in :func:`grouped_folds`, one test group per fold in
:func:`group_out_folds`), the validation draw and the mask assembly all live here. Keeping the
validation draw in :func:`validation_split` also keeps the folds
reproducible across modes: the validation slice is drawn with a generator seeded from
``random_state`` on every fold, which is a property of this module rather than of any one
splitter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.registry.splitter._groups import MODES, in_groups, pair_groups, source_samples
from drevalpy.registry.splitter._validation import validate_parts
from drevalpy.types import Fold, SelectionMask

if TYPE_CHECKING:
    from collections.abc import Iterator

    from drevalpy.data.quality import CurveQuality
    from drevalpy.registry.splitter import Validation
    from drevalpy.types import Dataset


def observed_mask(dataset: Dataset, quality: CurveQuality) -> np.ndarray:
    """Return the pairs with a finite response that also pass the curve-quality rule.

    A splitter calls this with the ``quality`` it was given, so the user's choice
    (``quality=`` in :func:`drevalpy.data.split`, ``--no-quality-filter`` on the command
    line) reaches it. With :meth:`~drevalpy.data.quality.CurveQuality.off` the result is
    plain finiteness and no response layer is read, so datasets without quality layers work.

    :param dataset: Dataset to read the response matrix and, for a rule, the quality layers from.
    :param quality: Curve-quality rule a pair must pass.
    :returns: Boolean sample-by-drug mask of usable pairs.
    :raises UnknownNameError: If *quality* needs a response layer *dataset* lacks (a ``KeyError``).
    """
    try:
        passed = quality.mask(dataset)
    except KeyError as error:
        raise UnknownNameError(
            f"{error.args[0]} The curve-quality rule needs it; pass CurveQuality.off() to skip the filter."
        ) from error
    return np.isfinite(dataset.response_matrix) & passed


def pairs_without_training_support(
    dataset: Dataset, train: SelectionMask, evaluation: SelectionMask
) -> tuple[SelectionMask, SelectionMask]:
    """Find evaluation pairs whose source sample or drug is absent from training.

    The masks can overlap. Their union counts each affected measurement once, including on a
    concatenated dataset where several studies can measure the same pair. This checks only
    the supplied masks, before any further filtering by a model.

    :param dataset: Dataset indexed by both masks. Rows sharing a ``source_sample_id`` count as one sample.
    :param train: Pairs used for fitting, for example ``fold.train`` during tuning or ``fold.train_val`` on refit.
    :param evaluation: Pairs to check, for example ``fold.val`` or ``fold.test``.
    :returns: Two subsets of ``evaluation``, first the pairs with an unseen sample, then those with an unseen drug.
    :raises InvalidInputError: If either mask has a different shape from the response matrix.
    """
    shape = (len(dataset.sample_ids), len(dataset.drug_ids))
    if train.shape != shape or evaluation.shape != shape:
        raise InvalidInputError(f"Expected masks of response shape {shape}, got {train.shape} and {evaluation.shape}.")
    samples = source_samples(dataset)
    seen_samples = np.isin(samples, samples[train.mask.any(axis=1)])
    seen_drugs = train.mask.any(axis=0)
    return (
        SelectionMask(evaluation.mask & ~seen_samples[:, None], evaluation.pair_seed),
        SelectionMask(evaluation.mask & ~seen_drugs, evaluation.pair_seed),
    )


def validation_split(indices: np.ndarray, validation_ratio: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle *indices* with a generator seeded from *random_state* and hold out the validation share.

    The built-in splitters hold out ``max(1, int(n * validation_ratio))``
    indices, or none for a ratio of 0.

    :param indices: The non-test indices of one fold.
    :param validation_ratio: Fraction of *indices* held out for validation.
    :param random_state: Seed of the shuffle.
    :returns: ``(train, validation)`` indices.
    """
    n_val = max(1, int(len(indices) * validation_ratio)) if validation_ratio > 0 else 0
    shuffled = np.random.default_rng(random_state).permutation(indices)
    return shuffled[n_val:], shuffled[:n_val]


def group_folds(
    n_groups: int,
    *,
    n_splits: int,
    validation_ratio: float,
    random_state: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Partition ``range(n_groups)`` into train, validation and test indices per fold.

    :param n_groups: Number of groups to distribute over the folds.
    :param n_splits: Number of folds; each group is in exactly one test set.
    :param validation_ratio: Fraction of the non-test groups held out for validation.
    :param random_state: Seed for both the fold assignment and the validation draw.
    :yields: One ``(train, validation, test)`` index triple per fold.
    """
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for train_val, test in kf.split(np.arange(n_groups)):
        train, validation = validation_split(train_val, validation_ratio, random_state)
        yield train, validation, test


def grouped_folds(
    dataset: Dataset,
    quality: CurveQuality,
    *,
    mode: Validation,
    n_splits: int,
    validation_ratio: float,
    random_state: int,
) -> list[Fold]:
    """Build the folds of *mode* by assigning whole leakage groups (:func:`pair_groups`) to the parts.

    The groups that have an observed pair are distributed over *n_splits* test sets with
    :func:`group_folds`.

    :param dataset: Dataset to split.
    :param quality: Curve-quality rule a pair must pass, see :func:`observed_mask`.
    :param mode: Leakage constraint whose groups are held out.
    :param n_splits: Number of folds.
    :param validation_ratio: Fraction of the non-test groups held out for validation.
    :param random_state: Seed of the folds and the validation draw.
    :returns: One ``Fold`` per fold.
    """
    observed = observed_mask(dataset, quality)
    groups = pair_groups(dataset, mode)
    present = np.unique(groups[observed])
    return [
        Fold(
            train=SelectionMask(observed & in_groups(groups, present[train])),
            test=SelectionMask(observed & in_groups(groups, present[test])),
            val=SelectionMask(observed & in_groups(groups, present[validation])),
        )
        for train, validation, test in group_folds(
            len(present), n_splits=n_splits, validation_ratio=validation_ratio, random_state=random_state
        )
    ]


def group_out_folds(
    dataset: Dataset, quality: CurveQuality, *, mode: Validation, validation_ratio: float, random_state: int
) -> list[Fold]:
    """Test on each group of *mode* in turn, and draw validation from the other groups by the mode's cut.

    The validation share of the other groups' pairs is drawn by the groups of
    :attr:`~drevalpy.registry.splitter._groups.LeakageGroups.cut` (for LStO: by (source sample,
    drug)), so a sample measured in two of the training studies is never in both training and
    validation.

    :param dataset: Dataset to split.
    :param quality: Curve-quality rule a pair must pass, see :func:`observed_mask`.
    :param mode: Leakage constraint whose groups are tested on, one per fold in group-ID order.
    :param validation_ratio: Fraction of the other groups' cut groups held out for validation.
    :param random_state: Seed of the validation draw.
    :returns: One ``Fold`` per group.
    """
    observed = observed_mask(dataset, quality)
    tested = pair_groups(dataset, mode)
    cut = pair_groups(dataset, MODES[mode].cut)
    folds = []
    for group in range(tested.max() + 1):
        in_group = tested == group
        rest = observed & ~in_group
        _, validation = validation_split(np.unique(cut[rest]), validation_ratio, random_state)
        val = rest & in_groups(cut, validation)
        folds.append(
            Fold(train=SelectionMask(rest & ~val), test=SelectionMask(observed & in_group), val=SelectionMask(val))
        )
    return folds


def early_stopping_split(
    dataset: Dataset, fold: Fold, mode: Validation, *, fraction: float = 0.25, usable: np.ndarray | None = None
) -> tuple[SelectionMask, SelectionMask]:
    """Cut a seeded *fraction* of the validation groups out of *fold* as its early-stopping set.

    ``max(1, int(n_groups * fraction))`` groups are drawn with a generator seeded from the
    validation mask's ``pair_seed``, or else the fold's ``random_state``, then all four
    parts (train, stopping, remaining validation, test) are validated against *mode*. With *usable*, the draw
    takes the groups that hold an observed usable validation pair first, in the order of the same seeded
    permutation, so a model that cannot use some entities does not get a stopping set it cannot train on. Without
    unusable pairs the draw is the same as without *usable*.

    :param dataset: Dataset the fold indexes.
    :param fold: Fold whose validation set is cut.
    :param mode: Leakage constraint of the fold's split mode.
    :param fraction: Share of the validation groups held out for early stopping.
    :param usable: Boolean matrix of the dataset's response shape marking the pairs the model can train on, or
        ``None`` when every pair is usable.
    :returns: ``(stopping, rest)`` with the validation mask's ``pair_seed``.
    :raises InvalidInputError: If the validation set has fewer than two groups of *mode*, or if neither the
        validation mask's ``pair_seed`` nor the fold's ``random_state`` is set.
    """
    cut = MODES[mode].cut
    groups = pair_groups(dataset, cut)
    validation = fold.val
    present = np.unique(groups[validation.mask])
    if len(present) < 2:
        ratio = "unknown" if fold.validation_ratio is None else fold.validation_ratio
        raise InvalidInputError(
            f"Early stopping under {mode} needs at least two {MODES[cut].unit} in the validation set, to hold "
            f"whole ones out, but the validation set of fold {fold.fold_index} has {len(present)} of the dataset's "
            f"{len(np.unique(groups))}. Raise validation_ratio (now {ratio}): "
            "drevalpy.experiment(validation_ratio=...), drevalpy experiment --validation-ratio, or "
            "drevalpy.split(..., validation_ratio=...)."
        )
    seed = validation.pair_seed if validation.pair_seed is not None else fold.random_state
    if seed is None:
        raise InvalidInputError(
            f"Fold {fold.fold_index} records no seed to draw its early-stopping holdout with: set its random_state "
            "(drevalpy.split and every registered splitter do), or a pair_seed on its validation mask."
        )
    order = np.random.default_rng(seed).permutation(present)
    if usable is not None:
        trainable = validation.mask & usable & ~np.isnan(dataset.response_matrix)
        has_usable = np.isin(order, np.unique(groups[trainable]))
        order = np.concatenate([order[has_usable], order[~has_usable]])
    chosen = order[: max(1, int(len(present) * fraction))]
    in_stopping = validation.mask & in_groups(groups, chosen)
    stopping = SelectionMask(in_stopping, validation.pair_seed)
    rest = SelectionMask(validation.mask & ~in_stopping, validation.pair_seed)
    validate_parts(
        {"train": fold.train, "stopping": stopping, "validation": rest, "test": fold.test},
        mode,
        dataset,
        context=f"early stopping of fold {fold.fold_index}",
    )
    return stopping, rest
