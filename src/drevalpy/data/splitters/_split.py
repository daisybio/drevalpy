"""Top-level ``split`` entry point: resolve a registered splitter and record the dataset-level fold fields."""

from __future__ import annotations

from dataclasses import replace
from typing import Final

from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.data.quality import CurveQuality
from drevalpy.types import Fold

#: Default number of cross-validation folds of :func:`split`, and of ``drevalpy.experiment`` and the CLI commands.
DEFAULT_N_SPLITS: Final = 5
#: Default fraction of each fold's training data held out for validation.
DEFAULT_VALIDATION_RATIO: Final = 0.1
#: Default seed of :func:`split` and root seed of ``drevalpy.experiment``.
DEFAULT_SEED: Final = 42


def split(
    dataset: DatasetLike,
    mode: str,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    validation_ratio: float = DEFAULT_VALIDATION_RATIO,
    seed: int = DEFAULT_SEED,
    quality: CurveQuality = CurveQuality(),
) -> list[Fold]:
    """Split a dataset using a registered splitter.

    :param dataset: Dataset, or the name or ``.h5mu`` path of one, or several to concatenate. Only the pairs that have
        its response measure are split, and each fold records the measure; to split on another one, pass
        ``dataset.with_measure(...)`` (see :meth:`~drevalpy.types.data.dataset.Dataset.with_measure`).
    :param mode: Registered splitter mode (e.g. "LSO", "LPO", "LDO", "LTO").
    :param n_splits: Number of CV folds.
    :param validation_ratio: Fraction of training data for validation.
    :param seed: Seed for reproducibility; handed to the splitter as ``random_state``.
    :param quality: Curve-quality rule handed to the splitter as ``quality=``. The built-in splitters leave out the
        pairs that fail it. The rule is recorded in each fold's ``quality`` as the one requested; a
        custom splitter may deliberately ignore it.
    :returns: List of Fold, one per fold, each recording the split mode, its position, the split arguments, the
        quality rule and the measure.
    :raises ValueError: If two folds have the same digest.
    """
    from drevalpy.registry.splitter import splitter_registry

    dataset = resolve_dataset(dataset)
    splitter = splitter_registry.get(mode)
    folds = splitter(dataset, n_splits=n_splits, validation_ratio=validation_ratio, random_state=seed, quality=quality)

    digests = [fold.digest for fold in folds]
    if len(set(digests)) != len(digests):
        raise ValueError(f"Duplicate fold digests generated: {digests}")

    return [
        replace(
            fold,
            split_mode=mode,
            fold_index=index,
            n_splits=len(folds),
            validation_ratio=validation_ratio,
            random_state=seed,
            quality=quality.to_metadata(),
            measure=dataset.measure,
        )
        for index, fold in enumerate(folds)
    ]
