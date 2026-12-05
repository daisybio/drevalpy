"""Batch-to-tensor helpers of the EnsembleMF predictor."""

from __future__ import annotations

import numpy as np
import torch

from .training import PairTensors

#: Share of the training pairs held out for early stopping when the run supplies none.
FALLBACK_VALIDATION_FRACTION = 0.1


def sorted_entities(entity_ids: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order the entity rows of *matrix* by identifier, as the DrEvalPy 1.7.0 model does.

    :param entity_ids: Identifier of each row of *matrix*.
    :param matrix: Feature matrix with one row per entity.
    :returns: Sorted identifiers, the matrix in that order and, for every original row, its sorted position.
    """
    order = np.argsort(entity_ids.astype(str), kind="stable")
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    return entity_ids[order], matrix[order], position


def _rows(pairs: PairTensors, rows: torch.Tensor) -> PairTensors:
    """Select pairs by position.

    :param pairs: Pairs to select from.
    :param rows: Positions to keep.
    :returns: The selected pairs.
    """
    return PairTensors(pairs.sample_idx[rows], pairs.drug_idx[rows], pairs.response[rows])


def split_pairs(train: PairTensors, validation: PairTensors | None, seed: int) -> tuple[PairTensors, PairTensors]:
    """Return the training and early-stopping pairs, holding out a seeded 10% when none were supplied.

    :param train: All training pairs.
    :param validation: Early-stopping pairs of the run, or ``None``.
    :param seed: Seed of the hold-out permutation; a negative seed draws an unseeded one.
    :returns: ``(training pairs, early-stopping pairs)``.
    :raises ValueError: If a fallback split is needed but fewer than two pairs exist.
    """
    if validation is not None and len(validation) > 0:
        return train, validation
    if len(train) < 2:
        msg = "EnsembleMF needs an early-stopping set or at least two training pairs to hold one out."
        raise ValueError(msg)
    generator = torch.Generator()
    if seed >= 0:
        generator.manual_seed(seed)
    else:
        generator.seed()
    perm = torch.randperm(len(train), generator=generator).to(train.response.device)
    n_val = max(1, int(FALLBACK_VALIDATION_FRACTION * len(train)))
    return _rows(train, perm[n_val:]), _rows(train, perm[:n_val])
