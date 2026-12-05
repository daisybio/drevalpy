"""Pre-compute featurizer outputs and store them in a dataset as views.

:func:`precompute` computes the output of one
:class:`~drevalpy.components.featurizers._dense.PrecomputableFeaturizer` (one that needs no
fitting, such as ``fingerprints`` or ``chemberta``) for every entity of its side at its default
settings and stores it as the featurizer's view: a ``response.varm`` key on the drug side, a
modality on the sample side. The settings are recorded under
:data:`~drevalpy.types.data.views.PRECOMPUTED_VIEWS_KEY` in ``mdata.uns``, so a model
whose featurizer has the same settings reads the view, and one with other settings computes
its own. :func:`precompute_all` does this for every registered precomputable featurizer whose
source views the dataset holds.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.dataset._anndata import precomputed_views
from drevalpy.types.data.dataset._mudata import no_pull_on_update
from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.views import PRECOMPUTED_VIEWS_KEY

logger = logging.getLogger(__name__)


def _store_view(
    dataset: Dataset, side: Side, view: str, ids: np.ndarray, matrix: np.ndarray, settings: dict[str, Any]
) -> None:
    """Store *matrix* as *view* of *side* and record the settings it was computed with.

    :param dataset: Dataset that receives the view.
    :param side: Side of the view.
    :param view: View name.
    :param ids: Entity IDs, one per row of *matrix*, in the order of the dataset's entities.
    :param matrix: Output with one row per entity.
    :param settings: Settings *matrix* was computed with.
    """
    mdata = dataset.mdata
    if side == Side.DRUG:
        mdata.mod["response"].varm[view] = matrix
    else:
        import anndata as ad
        import pandas as pd

        columns = [str(column) for column in range(matrix.shape[1])]
        # The index is named as the dataset's, as the curated screens name it ``sample_id``: mudata 0.3 cannot
        # join modalities whose indexes are named differently.
        index = pd.Index(ids, dtype=str, name=mdata.obs.index.name)
        mdata.mod[view] = ad.AnnData(matrix, obs=pd.DataFrame(index=index), var=pd.DataFrame(index=columns))
        with no_pull_on_update():
            mdata.update()
    record_settings(dataset, side, view, settings)


def record_settings(dataset: Dataset, side: Side, view: str, settings: Mapping[str, Any]) -> None:
    """Record under :data:`~drevalpy.types.data.views.PRECOMPUTED_VIEWS_KEY` the settings *view* was computed with.

    :func:`precompute` records the views it stores; a dataset that holds a view computed at other
    than the default settings records them too, or a featurizer at its defaults reads the view.

    :param dataset: Dataset holding *view*.
    :param side: Side of the view.
    :param view: View name.
    :param settings: Settings of the featurizer the view was computed with, as its ``settings`` give them.
    """
    mdata = dataset.mdata
    record = precomputed_views(mdata)
    record.setdefault(side, {})[view] = dict(settings)
    mdata.uns[PRECOMPUTED_VIEWS_KEY] = json.dumps(record)


def precompute(dataset: Dataset, featurizer_name: str, side: Side) -> str | None:
    """Compute one featurizer's output at its default settings and store it as its view.

    Nothing is computed when the dataset already holds the view and the featurizer would read it.

    :param dataset: Dataset whose entities are featurized and which receives the view.
    :param featurizer_name: Registry name of the featurizer.
    :param side: Side to featurize, whose registry holds *featurizer_name*.
    :returns: The view written, or ``None`` when the dataset already held it.
    :raises ValueError: If the featurizer cannot be precomputed (it is not a ``PrecomputableFeaturizer``).
    """
    from drevalpy.components.featurizers._dense import PrecomputableFeaturizer
    from drevalpy.registry.featurizer import get as get_featurizer

    cls = get_featurizer(featurizer_name, side)
    if not issubclass(cls, PrecomputableFeaturizer):
        msg = f"featurizer {featurizer_name!r} needs fitting or reads no view of its own, so it cannot be precomputed"
        raise ValueError(msg)
    featurizer = cls.at_defaults()
    source = FeatureSource(dataset, side)
    ids = np.asarray(source.entity_ids(), dtype=str)
    if featurizer.reads_view(source):
        return None
    logger.info("Precomputing %s into view %r", featurizer_name, featurizer.view)
    matrix = featurizer.compute(source, ids).astype(np.float32)
    _store_view(dataset, side, featurizer.view, ids, matrix, featurizer.settings)
    return featurizer.view


def precompute_all(dataset: Dataset) -> list[str]:
    """Pre-compute every registered precomputable featurizer, on its side.

    A featurizer is skipped when the dataset lacks its source views; one that fails is logged
    and skipped.

    :param dataset: Dataset whose entities are featurized and which receives the views.
    :returns: The views written.
    """
    from drevalpy.components.featurizers._dense import PrecomputableFeaturizer
    from drevalpy.registry.featurizer import featurizer_registries

    written: list[str] = []
    for side, registry in featurizer_registries.items():
        for name, cls in registry.items():
            if not issubclass(cls, PrecomputableFeaturizer):
                continue
            source = FeatureSource(dataset, side)
            if not all(view in source for view in cls.source_views):
                logger.debug("Skipping %s: source views %s not available", name, cls.source_views)
                continue
            try:
                view = precompute(dataset, name, side)
            except (ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
                logger.warning("Failed to precompute %s: %s", name, exc)
                continue
            if view is not None:
                written.append(view)
    return written
