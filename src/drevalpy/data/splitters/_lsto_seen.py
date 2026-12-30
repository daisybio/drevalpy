"""Restrict a held-out study to source samples and drugs observed in training.

Keep the ordinary study split and its validation draw. The two endpoints can be observed
in different training pairs or studies. A repeat measurement of the same pair across
studies is eligible too. The target study never contributes to the training masks.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import warnings
from dataclasses import replace

import numpy as np

from drevalpy.data.quality import CurveQuality
from drevalpy.data.splitters._folds import observed_mask
from drevalpy.data.splitters.builtins import leave_study_out
from drevalpy.errors import InvalidInputError
from drevalpy.registry.splitter import SplitValidationError, Validation, register, splitter_registry
from drevalpy.registry.splitter._groups import SOURCE_SAMPLE_COLUMN
from drevalpy.types import Dataset, Fold, SelectionMask


def _study_axes(dataset: Dataset) -> str:
    """Get aligned study and source IDs without turning missing values into a shared sample."""
    import pandas as pd

    studies = dataset.sample_column("study", dataset.sample_ids)
    try:
        sources = dataset.sample_column(SOURCE_SAMPLE_COLUMN, dataset.sample_ids)
    except KeyError as error:
        raise InvalidInputError(
            "LStOSeen needs source_sample_id. Combine studies with drevalpy.data.concat."
        ) from error
    axes = (dataset.sample_ids, dataset.drug_ids, studies, sources)
    for name, ids in zip(("sample ID", "drug ID", "study", SOURCE_SAMPLE_COLUMN), axes, strict=True):
        if pd.isna(ids).any() or np.any(np.char.strip(ids.astype(str)) == ""):
            raise InvalidInputError(f"LStOSeen requires non-empty {name} values.")
    if np.unique(dataset.sample_ids.astype(str)).size != len(dataset.sample_ids):
        raise InvalidInputError("LStOSeen requires unique study-specific sample IDs.")
    if np.unique(dataset.drug_ids.astype(str)).size != len(dataset.drug_ids):
        raise InvalidInputError("LStOSeen requires unique drug IDs.")
    ordered = [axis.astype(str).tolist() for axis in axes]
    return hashlib.sha256(json.dumps([dataset.measure, *ordered]).encode()).hexdigest()


def _study_digest(axes: str, usable: np.ndarray, fold: Fold) -> str:
    """Bind the selected masks to their study, ordered axes and original pool of usable pairs."""
    record = (axes, fold.test_study, fold.digest, fold.quality)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())
    digest.update(usable.tobytes())
    return digest.hexdigest()


def _study_splitter(mode: str) -> bool:
    """Accept the built-in or a registered delegate with the same study validation."""
    if mode not in splitter_registry or mode == "LStO":
        return False
    if mode == "LStOSeen":
        return inspect.unwrap(splitter_registry.get(mode)) is inspect.unwrap(leave_seen_study_out)
    return splitter_registry.metadata(mode)["validation"] == Validation.LStO


def prepare_study_fold(dataset: Dataset, fold: Fold) -> Fold:
    """Check a saved LStOSeen fold before fitting and restore its full validation mask.

    :param dataset: Dataset on which the model will train.
    :param fold: Fold to check. Other splitters and final training have no study restriction.
    :returns: The fold with any previous stopping set restored to validation.
    :raises SplitValidationError: If the splitter, masks, IDs or usable pairs changed.
    """
    mode = fold.split_mode
    if fold.study_digest is None:
        if fold.target_pairs is not None or (
            mode == "LStOSeen" and _study_splitter(mode) and (fold.test_study is not None or len(fold.test))
        ):
            raise SplitValidationError("Missing LStOSeen study digest. Split again.")
        return fold
    if not _study_splitter(mode):
        raise SplitValidationError(
            "The registered splitter has changed since this LStOSeen fold was made. Split again."
        )
    if fold.quality is None:
        raise SplitValidationError("Missing LStOSeen quality rule. Split again.")
    try:
        axes = _study_axes(dataset)
        quality = replace(CurveQuality.off(), **fold.quality)
        usable = observed_mask(dataset, quality)
    except (KeyError, TypeError, ValueError) as error:
        raise SplitValidationError(f"Cannot check this LStOSeen fold. Split again. {error}") from error
    if fold.study_digest != _study_digest(axes, usable, fold):
        raise SplitValidationError("LStOSeen study, IDs, measure, quality, usable pairs or masks changed. Split again.")
    studies = dataset.sample_column("study", dataset.sample_ids).astype(str)
    if fold.target_pairs != np.count_nonzero(usable[studies == fold.test_study]):
        raise SplitValidationError("LStOSeen target pair count changed. Split again.")
    if fold.stopping is not None:
        return replace(fold, val=fold.val | fold.stopping, stopping=None)
    return fold


def missing_support(dataset: Dataset, train: SelectionMask, test: SelectionMask) -> tuple[SelectionMask, SelectionMask]:
    """Find test measurements with no training response for their source sample or drug.

    :param dataset: Combined studies.
    :param train: Labelled pairs at split time or after the final model's filters.
    :param test: Target measurements to check.
    :returns: The two potentially overlapping subsets, by source sample and by drug.
    """
    sources = dataset.sample_column(SOURCE_SAMPLE_COLUMN, dataset.sample_ids).astype(str)
    samples = np.isin(sources, sources[train.mask.any(axis=1)])
    return SelectionMask(test.mask & ~samples[:, None]), SelectionMask(test.mask & ~train.mask.any(axis=0))


@register(
    "LStOSeen",
    description="Leave-Study-Out: test only source samples and drugs with training responses",
    validation=Validation.LStO,
)
def leave_seen_study_out(
    dataset: Dataset,
    n_splits: int = 5,
    validation_ratio: float = 0.1,
    random_state: int = 42,
    *,
    quality: CurveQuality,
) -> list[Fold]:
    """Keep the LStO training and validation sets and restrict the test pairs of each study.

    :param dataset: Studies combined with ``drevalpy.data.concat``.
    :param n_splits: Ignored, as for LStO.
    :param validation_ratio: Share of source pairs reserved for validation.
    :param random_state: Seed of the LStO validation draw.
    :param quality: Curve-quality rule applied before checking training support.
    :returns: One fold per study. ``target_pairs`` counts usable pairs before restriction.
    :raises InvalidInputError: If the ratio or IDs are invalid or any study has no eligible test pairs.
    """
    if not 0 <= validation_ratio < 1:
        raise InvalidInputError("LStOSeen needs 0 <= validation_ratio < 1.")
    axes = _study_axes(dataset)
    folds = leave_study_out(dataset, n_splits, validation_ratio, random_state, quality=quality)
    result = []
    for fold in folds:
        sample, drug = missing_support(dataset, fold.train, fold.test)
        test = SelectionMask(fold.test.mask & ~(sample.mask | drug.mask))
        total = len(fold.test)
        if not len(test):
            raise InvalidInputError(
                f"LStOSeen has no eligible test pairs among {total} usable pairs in study {fold.test_study!r}. "
                "Check source_sample_id, drug IDs and validation_ratio, or use LStO."
            )
        if len(test) < total:
            warnings.warn(
                f"LStOSeen keeps {len(test)} of {total} usable test pairs in study {fold.test_study!r}. "
                "The others lack a source sample or drug in training.",
                stacklevel=2,
            )
        selected = replace(fold, split_mode="LStOSeen", test=test, target_pairs=total, quality=quality.to_metadata())
        usable = fold.train.mask | fold.val.mask | fold.test.mask
        result.append(replace(selected, study_digest=_study_digest(axes, usable, selected)))
    return result
