"""Check the common study test set against labelled inputs of the final predictor before prediction."""

from __future__ import annotations

import numpy as np

from drevalpy.data.splitters._lsto_seen import missing_support
from drevalpy.errors import InvalidInputError
from drevalpy.registry.splitter import Validation
from drevalpy.registry.splitter._groups import in_groups, pair_groups
from drevalpy.types import Dataset, Fold, SelectionMask


def study_input_digest(dataset: Dataset) -> str:
    """Prevent resuming a restricted study run after changing its responses or features.

    :param dataset: Combined studies. Hash the arrays and annotations without copying the MuData.
    :returns: A cache key for the in-memory inputs, including feature availability.
    """
    import joblib

    data = dataset.mdata
    inputs = {
        key: (
            view.X,
            dict(view.layers),
            dict(view.obsm),
            dict(view.varm),
            view.obs.to_dict(),
            view.var.to_dict(),
            view.obs_names.to_numpy(),
            view.var_names.to_numpy(),
        )
        for key, view in data.mod.items()
    }
    return joblib.hash((inputs, data.obs.to_dict(), dict(data.uns)))


def study_coverage(dataset: Dataset, fold: Fold, positions: list[np.ndarray]) -> dict[str, int]:
    """Record the denominator and count repeated target pairs without storing any source identifiers.

    :param dataset: Combined studies.
    :param fold: Prepared study holdout with a checked target count.
    :param positions: Flat response indices passed to the predictor, one array per fit.
    :returns: Counts to accompany the test size and the run's scored count.
    :raises InvalidInputError: If model filtering removes support for any retained test pair.
    """
    if fold.target_pairs is None:
        raise InvalidInputError("LStOSeen needs a checked target pair count. Split again.")
    fitted = np.zeros(fold.shape, dtype=bool)
    for indices in positions:
        fitted.flat[indices] = True
    sample, drug = missing_support(dataset, SelectionMask(fitted), fold.test)
    missing = len(sample | drug)
    if missing:
        raise InvalidInputError(
            f"LStOSeen cannot score study {fold.test_study!r}: {missing} of {len(fold.test)} test pairs lack "
            f"training support after model filtering (missing sample: {len(sample)}, missing drug: {len(drug)}, "
            f"both: {len(sample) + len(drug) - missing}). Check feature coverage or use LStO."
        )
    source = fold.train_val.mask
    if fold.stopping is not None:
        source = source | fold.stopping.mask
    groups = pair_groups(dataset, Validation.LPO)
    return {
        "target_pairs": fold.target_pairs,
        "fitted_pairs": int(fitted.sum()),
        "repeated_pairs": int(np.count_nonzero(fold.test.mask & in_groups(groups, groups[source]))),
        "repeated_in_fit": int(np.count_nonzero(fold.test.mask & in_groups(groups, groups[fitted]))),
    }
