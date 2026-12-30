"""Validate folds and capture the execution record of a run before tuning or training."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from drevalpy.data.splitters._folds import early_stopping_split
from drevalpy.data.splitters._lpo_seen import uses_training_support, validate_training_support
from drevalpy.errors import InvalidInputError
from drevalpy.models.spec import ModelSpec
from drevalpy.registry.splitter import SplitValidationError, Validation, splitter_registry
from drevalpy.registry.splitter._groups import MODES
from drevalpy.registry.splitter._validation import validate_folds
from drevalpy.types import Dataset, Fold, SelectionMask
from drevalpy.types.enums import EarlyStopping, ModelScope


def _scope_provenance(scope: SelectionMask | None) -> dict[str, Any] | None:
    if scope is None:
        return None
    return {
        "shape": list(scope.shape),
        "count": len(scope),
        "pair_seed": scope.pair_seed,
        "sha256": hashlib.sha256(scope.mask.tobytes()).hexdigest(),
    }


def _fold_provenance(fold: Fold) -> dict[str, Any]:
    """Return serializable scope checksums, counts, and pair-order seeds for *fold*."""
    return {
        "training": _scope_provenance(fold.train),
        "stopping": _scope_provenance(fold.stopping),
        "validation": _scope_provenance(fold.val),
        "final_training": _scope_provenance(fold.train_val),
        "test": _scope_provenance(fold.test),
    }


def _validation_of(mode: str) -> Validation:
    """Return the leakage constraint of split *mode*; an unregistered mode is checked as its own name or LPO."""
    validation = splitter_registry.metadata(mode)["validation"] if mode in splitter_registry else mode
    return Validation(validation) if validation in MODES else Validation.LPO


def check_mode_supported(model: ModelSpec, mode: str) -> None:
    """Reject a model that cannot be scored under split *mode* before any work is done.

    A single-drug model fits one estimator per drug, so it has no prediction for the unseen
    drugs of a mode that holds drugs out (LDO).

    :param model: Named model spec.
    :param mode: Split mode the model would be evaluated under.
    :raises InvalidInputError: If *model* is a single-drug model and *mode* holds out drugs.
    """
    if _validation_of(mode) == "LDO" and model.config.scope is ModelScope.SINGLE_DRUG:
        raise InvalidInputError(
            f"{model.name} is a single-drug model: it fits one model per drug and cannot predict the unseen "
            f"drugs of {mode}; evaluate it under another split mode."
        )


def prepare_fold(model: ModelSpec, dataset: Dataset, fold: Fold) -> Fold:
    """Validate the original fold and reserve stopping data for models that use it.

    :param model: Named model spec.
    :param dataset: Dataset the fold indexes.
    :param fold: Original training, validation, and test partition.
    :returns: Fold with the validation and stopping masks used during fitting.
    :raises SplitValidationError: If an LPOSeen fold is stale or holds out a source sample or drug entirely.
    """
    requires_support = uses_training_support(fold.split_mode) if fold.split_mode else fold.support_digest is not None
    if fold.support_digest is not None and not requires_support:
        raise SplitValidationError("The registered splitter has changed since this LPOSeen fold was made. Split again.")
    if requires_support and fold.stopping is not None:
        # A saved, prepared fold already has part of its validation mask set aside.
        fold = replace(fold, val=fold.val | fold.stopping, stopping=None)
    validation = _validation_of(fold.split_mode)
    check_mode_supported(model, fold.split_mode)
    validate_folds([fold], validation, dataset)
    if requires_support:
        validate_training_support(dataset, fold)
    stopping, validation_scope = None, fold.val
    if model.early_stopping is not EarlyStopping.NONE:
        from drevalpy.models.drp_model import usable_pair_mask

        stopping, validation_scope = early_stopping_split(
            dataset, fold, validation, usable=usable_pair_mask(model, dataset)
        )
    return replace(fold, val=validation_scope, stopping=stopping)


def execution_record(model: ModelSpec, fold: Fold, *, tuning: dict[str, Any] | None, seed: int) -> dict[str, Any]:
    """Capture how a run is made, before training.

    :param model: Named model spec.
    :param fold: Prepared fold whose mask checksums and pair order are recorded.
    :param tuning: Resolved tuning settings, or ``None`` when the model uses its defaults.
    :param seed: Root seed of the run.
    :returns: The ``config`` of the model, the ``scopes`` of the fold, the ``tuning`` settings, the ``seed``, and
        whether the model is ``transductive`` with the names of its ``transductive_components``.
    """
    return {
        "config": model.config.model_dump(mode="json"),
        "scopes": _fold_provenance(fold),
        "tuning": tuning,
        "seed": seed,
        "transductive": model.transductive,
        "transductive_components": list(model.transductive_components),
    }
