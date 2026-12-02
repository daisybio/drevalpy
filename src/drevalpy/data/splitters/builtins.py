"""Built-in cross-validation splitters: LDO, LSO, LPO, LStO, and LTO.

LDO, LSO, LPO and LTO are one splitter each over :func:`~drevalpy.data.splitters._folds.grouped_folds`, made from the
same function by :func:`_grouped_splitter`; ``LStO`` builds its folds from the studies and has its own function.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.data.splitters._folds import group_out_folds, grouped_folds
from drevalpy.registry.splitter import Splitter, Validation, register
from drevalpy.types import Dataset, Fold

if TYPE_CHECKING:
    from drevalpy.data.quality import CurveQuality


def _grouped_splitter(mode: Validation) -> Splitter:
    """Return the splitter of *mode* that assigns whole leakage groups to the test sets.

    :param mode: The split mode, which names the leakage group of a pair.
    :returns: A splitter whose folds each test on a distinct part of the groups.
    """

    def splitter(
        dataset: Dataset,
        n_splits: int = 5,
        validation_ratio: float = 0.1,
        random_state: int = 42,
        *,
        quality: CurveQuality,
    ) -> list[Fold]:
        """Generate the folds where each leakage group of the mode appears in exactly one test set."""
        return grouped_folds(
            dataset, quality, mode=mode, n_splits=n_splits, validation_ratio=validation_ratio, random_state=random_state
        )

    return splitter


def leave_study_out(
    dataset: Dataset,
    n_splits: int = 5,
    validation_ratio: float = 0.1,
    random_state: int = 42,
    *,
    quality: CurveQuality,
) -> list[Fold]:
    """Generate LStO folds: one fold per study, tested on that study and trained on the others.

    :param dataset: Dataset with a ``study`` sample column (built with ``drevalpy.data.concat``).
    :param n_splits: Ignored; there is always one fold per study.
    :param validation_ratio: Fraction of the training pairs held out for validation.
    :param random_state: Seed for the validation draw.
    :param quality: Curve-quality rule a pair must pass to be used.
    :returns: One ``Fold`` per study.
    :raises KeyError: If the dataset has no ``study`` column.
    :raises ValueError: If the dataset has fewer than two studies.
    """
    try:
        studies = dataset.sample_column("study", dataset.sample_ids).astype(str)
    except KeyError as error:
        raise KeyError(f"LStO needs a 'study' sample column; build it with drevalpy.data.concat. {error}") from error
    unique_studies = np.unique(studies)
    if len(unique_studies) < 2:
        raise ValueError(f"LStO needs at least two studies, found {len(unique_studies)}.")

    folds = group_out_folds(dataset, quality, mode="LStO", validation_ratio=validation_ratio, random_state=random_state)
    return [replace(fold, test_study=str(study)) for fold, study in zip(folds, unique_studies, strict=True)]


#: The split modes in registration order, which is the order they are listed in, and what each is for.
_DESCRIPTIONS = {
    Validation.LDO: "Leave-Drug-Out: test folds contain unseen drugs",
    Validation.LSO: "Leave-Sample-Out: test folds contain unseen samples",
    Validation.LPO: "Leave-Pair-Out: groups by (sample, drug) pairs",
    Validation.LStO: "Leave-Study-Out: test folds contain one unseen study",
    Validation.LTO: "Leave-Tissue-Out: test folds contain unseen tissue types",
}

for _mode, _description in _DESCRIPTIONS.items():
    register(_mode.value, description=_description, validation=_mode)(
        leave_study_out if _mode is Validation.LStO else _grouped_splitter(_mode)
    )
