"""Randomization test utilities for feature importance analysis."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from drevalpy.data._resolve import DatasetLike, resolve_dataset
from drevalpy.log import get_logger
from drevalpy.models.spec import ModelSpec, resolve_model
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import Side
from drevalpy.types.enums import RandomizationMode, RandomizationType

logger = get_logger(__name__)


#: Mode code -> (the views it ranges over, whether each test randomizes that view alone or all the others).
_MODES: dict[RandomizationMode, tuple[Side, str]] = {
    RandomizationMode.SVRC: (Side.SAMPLE, "single"),
    RandomizationMode.SVCC: (Side.SAMPLE, "complement"),
    RandomizationMode.SVRD: (Side.DRUG, "single"),
    RandomizationMode.SVCD: (Side.DRUG, "complement"),
}


def _planned_tests(model_spec: ModelSpec, modes: Sequence[RandomizationMode]) -> dict[tuple[str, str], list[str]]:
    """Return the views each ``(mode, view)`` randomization test replaces.

    :param model_spec: Model whose featurizers define the available views.
    :param modes: The modes.
    :returns: Views to randomize, by ``(mode, view)``.
    """
    views_of = {side: root.views() for side, root in model_spec.config.featurizers().items()}
    tests: dict[tuple[str, str], list[str]] = {}
    for mode in modes:
        side, scope = _MODES[mode]
        for view in views_of.get(side, []):
            tests[(mode.value, view)] = [view] if scope == "single" else [v for v in views_of[side] if v != view]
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
    dataset has its ``randomization`` field set to ``(mode, view)``. A test that
    would randomize nothing, because the dataset lacks the view or the model has
    no other view to randomize, is skipped with a warning, so no returned dataset
    carries a randomization label it did not earn.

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

    results: list[Dataset] = []
    for (mode, view), views in tests.items():
        if not views:
            logger.warning("Skipping the %s randomization test of '%s': no other view to randomize", mode, view)
            continue
        views = sorted(views)
        identity = json.dumps([seed, randomization_type, mode, view, views], separators=(",", ":"))
        test_seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "big")
        try:
            ds = dataset.with_randomized_views(
                views, randomization_type=randomization_type, random_state=test_seed, randomization=(mode, view)
            )
        except KeyError as error:
            logger.warning("Skipping the %s randomization test of '%s': %s", mode, view, error.args[0])
            continue
        ds.randomization_provenance = {
            "root_seed": seed,
            "effective_seed": test_seed,
            "type": RandomizationType(randomization_type).value,
            "views": views,
        }
        results.append(ds)
    return results
