"""Randomization test utilities for feature importance analysis."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from drevalpy._utils.seed import digest32
from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.errors import InvalidInputError
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import Side
from drevalpy.types.enums import RandomizationMode, RandomizationType
from drevalpy.types.randomization import Randomization

logger = logging.getLogger(__name__)


#: Mode code -> (the views it ranges over, whether each test randomizes that view alone, not all the others).
_MODES: dict[RandomizationMode, tuple[Side, bool]] = {
    RandomizationMode.SVRC: (Side.SAMPLE, True),
    RandomizationMode.SVCC: (Side.SAMPLE, False),
    RandomizationMode.SVRD: (Side.DRUG, True),
    RandomizationMode.SVCD: (Side.DRUG, False),
}


def _planned_tests(
    model_spec: ModelSpec, modes: Sequence[RandomizationMode]
) -> dict[tuple[RandomizationMode, str], list[str]]:
    """Return the views each ``(mode, view)`` randomization test replaces.

    :param model_spec: Model whose featurizers define the available views.
    :param modes: The modes.
    :returns: Views to randomize, by ``(mode, view)``.
    """
    views_of = {side: root.views() for side, root in model_spec.config.featurizers().items()}
    tests: dict[tuple[RandomizationMode, str], list[str]] = {}
    for mode in modes:
        side, single = _MODES[mode]
        for view in views_of.get(side, []):
            tests[(mode, view)] = [view] if single else [v for v in views_of[side] if v != view]
    return tests


def randomization(
    model: ModelSpec | str,
    dataset: DatasetLike,
    modes: Sequence[RandomizationMode | str],
    *,
    randomization_type: RandomizationType = RandomizationType.PERMUTATION,
    seed: int = 42,
) -> list[Dataset]:
    """Generate randomized datasets for feature importance testing.

    For each randomization test (determined by model views and mode), produces
    a copy of the dataset with the relevant views shuffled. Each returned
    dataset has its ``randomization`` set to the :class:`~drevalpy.types.randomization.Randomization` of its
    test, with the seeds it was made with. A test that would randomize nothing, because the dataset lacks the view,
    the model has no other view to randomize or a view cannot be randomized, is skipped with a warning, so no
    returned dataset carries a randomization it did not earn.

    :param model: Model recipe, or the zoo name or recipe string of one; its config defines the available views.
    :param dataset: Original dataset to randomize, or the name or ``.h5mu`` path of one, or several to concatenate.
    :param modes: Randomization modes; a string is looked up as a ``RandomizationMode``, which raises
        ``ValueError`` for an unknown one.
    :param randomization_type: How to replace the view.
    :param seed: Root seed; each test derives its own seed from it.
    :returns: List of randomized datasets.
    """
    model_spec = resolve_model(model)
    dataset = resolve_dataset(dataset)
    tests = _planned_tests(model_spec, [RandomizationMode(mode) for mode in modes])

    randomization_type = RandomizationType(randomization_type)
    results: list[Dataset] = []
    for (mode, view), views in tests.items():
        if not views:
            logger.warning("Skipping the %s randomization test of '%s': no other view to randomize", mode, view)
            continue
        views = sorted(views)
        test_seed = digest32([seed, randomization_type, mode, view, views])
        test = Randomization(mode, view, randomization_type, tuple(views), seed, test_seed)
        try:
            results.append(dataset.with_randomization(test))
        except (KeyError, InvalidInputError) as error:
            logger.warning("Skipping the %s randomization test of '%s': %s", mode, view, error.args[0])
    return results
