"""Leave pairs out while keeping every observed source sample and drug in training.

A column of the incidence matrix is one observed (source sample, drug) group. Its two
entries mark the endpoints that training on that group covers. A group that alone covers
an endpoint must stay in training. This is a single pass: those groups still cover their
other endpoints in every fold.

Start with ordinary shuffled folds on the remaining groups. If coverage fails, solve
for test and validation together, initially moving only affected groups and a random
pool of exchange partners. Expand the pool before declaring a split infeasible.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.data.quality import CurveQuality
from drevalpy.data.splitters._folds import group_folds, observed_mask, pairs_without_training_support, validation_split
from drevalpy.errors import InvalidInputError, UnknownNameError
from drevalpy.registry.splitter import SplitValidationError, Validation, splitter_registry
from drevalpy.registry.splitter._groups import pair_groups, source_samples
from drevalpy.types import Fold, SelectionMask

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from drevalpy.types import Dataset


def uses_training_support(mode: str) -> bool:
    """Check the registered implementation, since a plugin can replace a built-in mode.

    :param mode: Split mode to look up.
    :returns: Whether the mode uses the built-in LPOSeen splitter.
    """
    from drevalpy.data.splitters.builtins import leave_seen_pairs_out

    if mode not in splitter_registry:
        return False
    return inspect.unwrap(splitter_registry.get(mode)) is inspect.unwrap(leave_seen_pairs_out)


def _support_digest(dataset: Dataset) -> str:
    """Identify the ordered axes and source groups indexed by the masks."""
    axes = (dataset.sample_ids, source_samples(dataset), dataset.drug_ids)
    return hashlib.sha256(json.dumps([axis.astype(str).tolist() for axis in axes]).encode()).hexdigest()


def validate_training_support(dataset: Dataset, fold: Fold) -> None:
    """Check the current data before using a positional LPOSeen fold for fitting.

    :param dataset: Dataset with the fold's measure selected.
    :param fold: Fold to check, including the quality rule saved at split time.
    :raises SplitValidationError: If the split is stale or a held-out endpoint is missing from training.
    """
    if fold.support_digest is not None and fold.support_digest != _support_digest(dataset):
        raise SplitValidationError("LPOSeen sample or drug IDs, order or source groups changed. Split again.")
    # Metadata stores only enabled rules. Starting from the defaults would silently restore disabled ones.
    quality = replace(CurveQuality.off(), **(fold.quality or {}))
    try:
        observed = observed_mask(dataset, quality)
    except UnknownNameError as error:
        raise SplitValidationError("LPOSeen needs the original quality layers. Restore them or split again.") from error
    held = fold.val.mask | fold.test.mask
    assigned = fold.train.mask | held
    if (assigned & ~observed).any() or (fold.support_digest is not None and not np.array_equal(assigned, observed)):
        raise SplitValidationError("LPOSeen usable pairs changed under the saved quality rule. Split again.")
    samples, drugs = pairs_without_training_support(dataset, fold.train, SelectionMask(held))
    if len(samples) or len(drugs):
        raise SplitValidationError("LPOSeen requires every evaluation source sample and drug in training.")


def _incidence(dataset: Dataset, observed: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
    """Return endpoint-by-group incidence and the group index of each observed measurement."""
    from scipy.sparse import csr_matrix

    _, first, inverse = np.unique(
        pair_groups(dataset, Validation.LPO)[observed], return_index=True, return_inverse=True
    )
    rows, columns = np.nonzero(observed)
    _, samples = np.unique(source_samples(dataset), return_inverse=True)
    endpoints = np.concatenate((samples[rows[first]], columns[first] + len(samples)))
    _, endpoints = np.unique(endpoints, return_inverse=True)
    groups = np.tile(np.arange(len(first)), 2)
    return csr_matrix((np.ones(len(groups), dtype=int), (endpoints, groups))), inverse


def _assign(incidence: csr_matrix, held: np.ndarray, movable: np.ndarray) -> np.ndarray | None:
    """Find a feasible assignment on the movable groups, or return None for proven infeasibility.

    Binary variables are ordered by part (test, validation), fold, then group. Conserve the
    size of each part and each group's test count. A group can be held out at most once in
    a fold. An endpoint can lose all its movable groups only if fixed training covers it.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import eye, hstack, kron, vstack

    k, n = held.shape[1], len(movable)
    active = incidence[:, movable]
    fixed_train = ~held.any(axis=0)
    fixed_train[:, movable] = False
    needs = (incidence @ fixed_train.T == 0).T
    capacity = np.asarray(active.sum(axis=1)).ravel() - needs
    limits = np.column_stack((np.ones((k, n)), capacity))
    per_fold = kron(eye(k), vstack((eye(n), active)))
    sizes = held[:, :, movable].sum(axis=2).ravel()
    tests = held[0][:, movable].sum(axis=0)
    result = milp(
        c=np.zeros(2 * k * n),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(kron(eye(2 * k), np.ones((1, n))), sizes, sizes),
            LinearConstraint(kron(np.repeat([1, 0], k), eye(n)), tests, tests),
            LinearConstraint(hstack((per_fold, per_fold)), ub=limits.ravel()),
        ],
    )
    if result.status == 2:
        return None
    if not result.success:
        raise InvalidInputError(f"LPOSeen could not determine feasibility: {result.message}")
    return result.x.reshape(2, k, n) > 0.5


def _cover(incidence: csr_matrix, held: np.ndarray, eligible: np.ndarray, seed: int, n_drugs: int) -> None:
    """Repair missing training coverage in place, keeping all fold sizes fixed."""
    train = ~held.any(axis=0)
    missing = (incidence @ train.T == 0).any(axis=1)
    if not missing.any():
        return
    # Each training group covers one source sample and one drug, including groups kept in training only.
    n_samples = incidence.shape[0] - n_drugs
    required = max(n_samples, n_drugs)
    smallest = train.sum(axis=1).min()
    if smallest < required:
        raise InvalidInputError(
            f"No LPOSeen split can cover {n_samples} source samples and {n_drugs} drugs in every fold. "
            f"The smallest training set has {smallest} of at least {required} required pair groups. "
            "Reduce validation_ratio or change n_splits."
        )
    affected = np.unique(incidence[missing].indices)
    rng = np.random.default_rng(seed)
    others = rng.permutation(np.setdiff1d(eligible, affected))
    size = max(len(affected), 2 * held.shape[1])
    while True:
        movable = rng.permutation(np.concatenate((affected, others[:size])))
        solution = _assign(incidence, held, movable)
        if solution is not None:
            held[:, :, movable] = solution
            return
        if size >= len(others):
            raise InvalidInputError(
                "No LPOSeen split with these fold sizes can keep every source sample and drug in training. "
                "Reduce validation_ratio or change n_splits."
            )
        size *= 2


def _draw(n: int, eligible: np.ndarray, n_splits: int | None, ratio: float, seed: int) -> np.ndarray:
    """Draw test and validation membership by group, with no test set for a final model."""
    if not 0 <= ratio < 1:
        raise InvalidInputError("LPOSeen needs 0 <= validation_ratio < 1.")
    if n_splits is None:
        held = np.zeros((2, 1, n), dtype=bool)
        held[1, 0, validation_split(eligible, ratio, seed)[1]] = True
        return held
    if n_splits > len(eligible):
        raise InvalidInputError(
            f"LPOSeen needs at least {n_splits} eligible pair groups for {n_splits} folds, found {len(eligible)}."
        )
    held = np.zeros((2, n_splits, n), dtype=bool)
    draws = group_folds(len(eligible), n_splits=n_splits, validation_ratio=ratio, random_state=seed)
    for i, (_, val, test) in enumerate(draws):
        held[0, i, eligible[test]] = True
        held[1, i, eligible[val]] = True
    return held


def seen_folds(
    dataset: Dataset, quality: CurveQuality, *, n_splits: int | None, validation_ratio: float, random_state: int
) -> list[Fold]:
    """Keep both endpoints of every usable pair in training throughout splitting.

    :param dataset: Dataset to split.
    :param quality: Curve-quality rule for the observed groups.
    :param n_splits: Number of test folds, or None for a final model's validation holdout.
    :param validation_ratio: Share of eligible non-test groups to validate on.
    :param random_state: Seed for the initial folds and the order of the groups during repair.
    :returns: The requested folds, or one fold with an empty test set for a final model.
    :raises InvalidInputError: If no pair can be held out.
    """
    observed = observed_mask(dataset, quality)
    if not observed.any():
        raise InvalidInputError("LPOSeen found no usable pairs.")
    digest = _support_digest(dataset)
    if n_splits is None and validation_ratio == 0:
        empty = SelectionMask(np.zeros_like(observed))
        return [Fold(SelectionMask(observed), empty, empty, quality=quality.to_metadata(), support_digest=digest)]
    incidence, inverse = _incidence(dataset, observed)
    singleton = np.diff(incidence.indptr) == 1
    pinned = np.unique(incidence[singleton].indices)
    eligible = np.setdiff1d(np.arange(incidence.shape[1]), pinned)
    if not len(eligible):
        raise InvalidInputError("LPOSeen has no eligible pair groups. Every pair is required in training.")
    held = _draw(incidence.shape[1], eligible, n_splits, validation_ratio, random_state)
    _cover(incidence, held, eligible, random_state, n_drugs=int(observed.any(axis=0).sum()))
    if len(pinned):
        warnings.warn(
            f"LPOSeen keeps {len(pinned)} of {incidence.shape[1]} pair groups "
            f"({np.isin(inverse, pinned).sum()} of {len(inverse)} measurements) in training only because "
            "their source sample or drug has no other usable pair.",
            stacklevel=2,
        )
    folds = []
    for test, val in zip(*held, strict=True):
        test_mask = np.zeros_like(observed)
        val_mask = np.zeros_like(observed)
        test_mask[observed] = test[inverse]
        val_mask[observed] = val[inverse]
        folds.append(
            Fold(
                SelectionMask(observed & ~test_mask & ~val_mask),
                SelectionMask(test_mask),
                SelectionMask(val_mask),
                quality=quality.to_metadata(),
                support_digest=digest,
            )
        )
    return folds
