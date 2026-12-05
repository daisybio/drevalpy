"""The repeats of a robustness test: copies of a fold, each numbered by its robustness repeat."""

from __future__ import annotations

from dataclasses import replace

from drevalpy.types import Fold


def robustness(fold: Fold, n_repeats: int) -> list[Fold]:
    """Generate the copies of *fold* that a robustness test runs, one per robustness repeat.

    Each returned Fold holds the same pairs as *fold* in a different order (the repeat number seeds the
    shuffle) and carries its ``robustness_repeat``, which the run seed includes, so the model's own
    randomness and its early-stopping holdout change as well. This tests how much the score varies
    between repeats.

    :param fold: Original fold.
    :param n_repeats: Number of robustness repeats.
    :returns: One Fold per repeat, with shuffled pair order.
    """
    return [
        replace(
            fold,
            train=fold.train.shuffled(seed=repeat),
            test=fold.test.shuffled(seed=repeat),
            val=fold.val.shuffled(seed=repeat),
            robustness_repeat=repeat,
        )
        for repeat in range(n_repeats)
    ]
