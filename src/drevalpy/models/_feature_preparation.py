"""Fit featurizers, prepare entity features once and select usable response pairs for a fit.

:func:`usable_pairs` asks each featurizer's ``valid_mask`` once per fit and keeps pairs whose
entities are usable. :func:`fit_featurizer` fits a featurizer on those pairs' entities, through the
run's :class:`~drevalpy.models._featurizer_cache.FeaturizerFitCache` when given one, and returns the
fitted instance. :func:`prepare_features` transforms unique entities with a fitted featurizer,
checks side and entity order, logs NaN-threshold warnings, and pads unusable rows back in. The two
are separate because the entities a featurizer fits on need not be the ones it transforms: a drug
model of a per-drug tuned model fits on the whole training scope and transforms its drug's entities.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.components._nan_threshold import warn_if_above_nan_threshold
from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput

if TYPE_CHECKING:
    from drevalpy.components.featurizers.featurizer import Featurizer
    from drevalpy.models._featurizer_cache import FeaturizerFitCache
    from drevalpy.types.data.feature_source import FeatureSource
    from drevalpy.types.data.response_table import ResponseTable


def entity_isin(entity_ids: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Return whether each of *entity_ids* is one of *allowed*, as ``np.isin`` does.

    Through a hash table: entity IDs are object arrays, for which ``np.isin`` compares element by element, and the
    pairs of a whole fold against its entities took seconds per call, once per drug and per-drug trial.

    :param entity_ids: Entity IDs to test, such as one per pair.
    :param allowed: Entity IDs to keep, possibly repeated.
    :returns: Boolean mask of the shape of *entity_ids*.
    """
    import pandas as pd

    return pd.Index(entity_ids).isin(allowed)


def unique_entity_ids(entity_ids: np.ndarray) -> np.ndarray:
    """Return unique entity IDs in first-seen order.

    :param entity_ids: Entity IDs, possibly repeated.
    :returns: Each ID once, in the order it first appears.
    """
    uniq, index = np.unique(entity_ids, return_index=True)
    return uniq[index.argsort()]


def usable_pairs(
    response: ResponseTable,
    stopping: ResponseTable | None,
    sides: tuple[tuple[str, Featurizer | None, FeatureSource | None], ...],
) -> tuple[ResponseTable, ResponseTable | None]:
    """Keep observed pairs whose entities are usable under each featurizer's ``valid_mask``.

    :param response: Training pairs.
    :param stopping: Early-stopping pairs, or ``None``.
    :param sides: ``(pair attribute, featurizer, source)`` per side.
    :returns: The usable training and early-stopping pairs, in their original order.
    """
    keep = ~np.isnan(response.response)
    keep_stopping = None if stopping is None else ~np.isnan(stopping.response)
    for attr, featurizer, source in sides:
        if featurizer is None or source is None:
            continue
        pair_ids = getattr(response, attr)
        stopping_ids = None if stopping is None else getattr(stopping, attr)
        ids = unique_entity_ids(pair_ids if stopping_ids is None else np.concatenate([pair_ids, stopping_ids]))
        valid = featurizer.valid_mask(source, ids)
        warn_if_above_nan_threshold(featurizer, valid, "fit")
        if valid.all():
            continue
        keep &= entity_isin(pair_ids, ids[valid])
        if keep_stopping is not None:
            keep_stopping &= entity_isin(stopping_ids, ids[valid])
    return response[keep], None if stopping is None else stopping[keep_stopping]


def _padded_block(block: FeatureBlock, valid: np.ndarray) -> FeatureBlock:
    """Restore entity rows with dtype-appropriate missing values (NaN or None)."""
    numeric = block.values.dtype.kind in "biufc"
    full = np.full(
        (len(valid), *block.values.shape[1:]),
        np.nan if numeric else None,
        dtype=np.result_type(block.values.dtype, np.float32) if numeric else object,
    )
    full[valid] = block.values
    return replace(block, values=full)


def _check_side(featurizer: Featurizer, source: FeatureSource) -> None:
    """Raise unless *featurizer* can run on the side of *source*.

    :param featurizer: Featurizer to run.
    :param source: Feature source of the featurizer's side.
    :raises ValueError: If the featurizer is bound to the other side.
    """
    side = getattr(featurizer, "side", None)
    if side is not None and side != source.side:
        msg = f"{type(featurizer).__name__} is a {side} featurizer and cannot be used on the {source.side} side"
        raise ValueError(msg)


def fit_featurizer(
    featurizer: Featurizer,
    source: FeatureSource,
    train_pair_ids: np.ndarray,
    es_pair_ids: np.ndarray | None,
    *,
    unlabelled_ids: np.ndarray | None = None,
    cache: FeaturizerFitCache | None = None,
    cache_key: str = "",
) -> Featurizer:
    """Fit *featurizer* on the usable entities of the training pairs, from *cache* when it holds the same fit.

    :param featurizer: Unfitted featurizer.
    :param source: Feature source of the featurizer's side.
    :param train_pair_ids: Usable training pair entity IDs to fit on, one per pair.
    :param es_pair_ids: Usable early-stopping pair entity IDs, or ``None``.
    :param unlabelled_ids: Usable entities the model will predict that are in no training or early-stopping pair;
        only a transductive featurizer gets them (:meth:`FitEntities.for_featurizer`).
    :param cache: Run-scoped fit cache, or ``None`` to fit in place.
    :param cache_key: :func:`~drevalpy.models._featurizer_cache.featurizer_config_key` of the featurizer's slot; only
        used with *cache*.
    :returns: The fitted featurizer: *featurizer* itself, or the cached copy on a hit.
    :raises ValueError: If the featurizer side mismatches *source*, or it requires early stopping without a holdout.
    """
    _check_side(featurizer, source)
    if featurizer.requires_early_stopping and (es_pair_ids is None or len(es_pair_ids) == 0):
        raise ValueError(f"{type(featurizer).__name__} requires a usable early-stopping holdout")
    entities = FitEntities(unique_entity_ids(train_pair_ids), train_pair_ids, es_pair_ids, unlabelled_ids)
    entities = entities.for_featurizer(featurizer)
    if cache is None:
        return featurizer.fit(source, entities)
    return cache.fit(featurizer, source, entities, cache_key)


def prepare_features(featurizer: Featurizer, source: FeatureSource, ids: np.ndarray) -> FeaturizerOutput:
    """Transform every unique entity in *ids* with a fitted *featurizer*.

    Unusable entities are excluded from ``transform`` and padded back with NaN (or ``None`` for object blocks).

    :param featurizer: Fitted featurizer.
    :param source: Feature source of the featurizer's side.
    :param ids: Entities to compute, possibly repeated (one per pair).
    :returns: Features in stable unique entity order.
    :raises ValueError: If the featurizer side mismatches *source*, or it reorders entities.
    """
    _check_side(featurizer, source)
    ids = unique_entity_ids(ids)
    valid = featurizer.valid_mask(source, ids)
    warn_if_above_nan_threshold(featurizer, valid, "transform")
    features = featurizer.transform(source, ids[valid])
    if not np.array_equal(features.entity_ids, ids[valid]):
        raise ValueError(f"{type(featurizer).__name__} must preserve requested entity order")
    if valid.all():
        return features
    padded = {name: _padded_block(block, valid) for name, block in features.blocks.items()}
    return FeaturizerOutput(ids, padded)
