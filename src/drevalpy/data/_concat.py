"""Concatenate datasets of different studies into one ordinary dataset."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from drevalpy.errors import InvalidInputError
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.dataset._mudata import no_pull_on_update
from drevalpy.types.data.views import STUDY_SEPARATOR, X_MEASURE_KEY, public_view_name
from drevalpy.types.enums import Join

from ._concat_stack import stack_response, stack_view
from ._concat_tables import listed, prefixed, stack_obs
from ._concat_uns import merge_uns
from ._range_auc import add_shared_auc, drop_harmonized

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

    from ._resolve import DatasetLike

logger = logging.getLogger(__name__)

_OWN_UNS_KEYS = frozenset({"dataset_name", "randomization"})
_NEW_OBS_COLUMNS = ("study", "source_sample_id")


def _check_names(datasets: Sequence[Dataset], name: str | None) -> list[str]:
    """Return the input names, which must be unique, non-empty and free of the row-ID separator."""
    names = [dataset.name for dataset in datasets]
    duplicated = sorted({item for item in names if names.count(item) > 1})
    if duplicated:
        raise InvalidInputError(f"Dataset names must be unique to tell the studies apart, got duplicates: {duplicated}")
    bad = [item for item in names if not item or STUDY_SEPARATOR in item]
    if bad or name == "":
        raise InvalidInputError(
            f"Dataset names must be non-empty and must not contain {STUDY_SEPARATOR!r}: {bad or [name]}"
        )
    return names


def _check_inputs(datasets: Sequence[Dataset], name: str | None) -> list[str]:
    """Validate the arguments of :func:`concat` and return the input names."""
    if len(datasets) < 2:
        raise InvalidInputError(f"concat needs at least two datasets, got {len(datasets)}")
    names = _check_names(datasets, name)
    randomized = [dataset.name for dataset in datasets if dataset.randomization is not None]
    if randomized:
        raise InvalidInputError(f"Randomized datasets cannot be concatenated: {randomized}")
    already = [dataset.name for dataset in datasets if set(_NEW_OBS_COLUMNS) & set(dataset.mdata.obs.columns)]
    if already:
        raise InvalidInputError(f"Datasets {already} already have a 'study' or 'source_sample_id' column in obs")
    return names


def _warn_not_carried(datasets: Sequence[Dataset]) -> None:
    """Warn about the drug views and embeddings in ``response.varm``/``obsm``, which concat does not carry over."""
    for dataset in datasets:
        response = dataset.response
        stored = [*response.obsm.keys(), *response.varm.keys()]
        if stored:
            logger.warning(
                "concat does not carry drug views or embeddings; dropped from %s: %s",
                dataset.name,
                listed(stored),
            )


def _stack_obs(datasets: Sequence[Dataset], names: Sequence[str]) -> pd.DataFrame:
    """Stack the global ``obs``: every input's rows, prefixed, plus ``study`` and ``source_sample_id``."""
    import pandas as pd

    frames = []
    for dataset, study in zip(datasets, names, strict=True):
        obs = dataset.mdata.obs
        frame = obs.set_axis(prefixed(study, obs.index), axis=0)
        frame["study"] = study
        frame["source_sample_id"] = obs.index.astype(str).to_numpy()
        frames.append(frame)
    obs = stack_obs(frames)
    obs["study"] = pd.Categorical(obs["study"], categories=list(names))
    return obs


def _groups(datasets: Sequence[Dataset]) -> list[tuple[str, list[ad.AnnData | None]]]:
    """Group the other modalities across inputs by public name: ``(key to store under, one per input)`` each.

    The sample views come first, then the extra response-shaped modalities (``response_*``).
    """
    groups: dict[str, tuple[str, list[ad.AnnData | None]]] = {}
    for position, dataset in enumerate(datasets):
        for key, adata in dataset.mdata.mod.items():
            if key != "response":
                _, slots = groups.setdefault(public_view_name(key), (key, [None] * len(datasets)))
                slots[position] = adata
    return sorted(groups.values(), key=lambda group: group[0].startswith("response_"))


def _stack_all_views(datasets: Sequence[Dataset], names: Sequence[str], join: Join) -> dict[str, ad.AnnData]:
    """Stack the sample views and the extra response-shaped modalities that every input has."""
    stacked: dict[str, ad.AnnData] = {}
    for key, slots in _groups(datasets):
        extra = key.startswith("response_")
        lacking = [name for name, adata in zip(names, slots, strict=True) if adata is None]
        if lacking and join is Join.EXACT and not extra:
            raise InvalidInputError(
                f"View '{key}' is missing in {lacking}; pass join='inner' to drop views that not every dataset has"
            )
        if lacking:
            logger.warning("concat dropped %s '%s', missing in %s", "modality" if extra else "view", key, lacking)
        elif extra:
            stacked[key] = stack_response(slots, names, where=key, strict_uns=lambda uns_key: uns_key == X_MEASURE_KEY)
        else:
            stacked[key] = stack_view(key, slots, names, join)
    return stacked


def concat(
    datasets: Sequence[DatasetLike],
    *,
    join: Join = Join.EXACT,
    name: str | None = None,
) -> Dataset:
    """Concatenate datasets, one per study, into one :class:`~drevalpy.types.data.dataset.Dataset`.

    The result is an ordinary dataset, which ``split``, ``run`` and ``aggregate`` take unchanged.
    Each row is one (study, sample), with the ID ``<study>::<sample_id>`` (the study is the input's
    ``name``) and the ``obs`` columns ``study`` and ``source_sample_id``, so a sample measured in two
    studies keeps both rows. Sample views are stacked row-wise; the drug IDs and response layers are
    the union, with NaN where a study did not measure a pair. Drug views and the embeddings in
    ``response.obsm``/``varm`` are not carried over. The inputs are not modified.

    The result also gets the response layers ``AUC_shared`` and ``AUC_shared_error`` and the drug columns
    ``auc_shared_low`` and ``auc_shared_high`` (µM), which make the curves of different studies comparable. Studies
    test a drug over different concentration ranges, so their own ``AUC`` layers are not. For each drug, every
    input that has it contributes the median of its curves' ``min_concentration`` and of their
    ``max_concentration``; the lower bound is the largest of the minima and the upper bound the
    smallest of the maxima, so the range is one every study tested. ``AUC_shared`` is the area under
    each curve's fitted four-parameter logistic over that range, normalised by its width in log10
    units (:func:`drevalpy.data._logistic.auc`), NaN where the studies share no range
    (``low >= high``), where the drug has no finite range, or where a curve parameter is NaN. The
    parameters are the layers ``pEC50`` (or ``X`` when it holds pEC50), ``slope``, ``front`` and ``back``.
    If an input lacks one of these or of ``min_concentration`` and ``max_concentration``, the three
    additions are skipped with one warning. ``AUC_shared_error`` is the delta-method standard error of
    ``AUC_shared`` from the parameter errors (``*_error``) and covariances (``cov_*``); if an input lacks
    one of those layers, it alone is skipped with one warning.

    The inputs' within-study ``AUC_harmonized`` and ``AUC_harmonized_error`` layers, their
    ``auc_harmonized_low`` and ``auc_harmonized_high`` drug columns and the same columns of
    ``uns["replicate_fits"]`` are not carried over, as each study's range is its own; one message
    says so.

    Raises ``InvalidInputError`` if fewer than two datasets are given, names are not unique, an input
    is randomized, feature names or units differ between inputs, or one drug ID
    has two different SMILES strings, and ``ValueError`` for a *join* other than ``exact`` or ``inner``.

    :param datasets: At least two datasets, or the registered names or ``.h5mu`` paths of them, with distinct names,
        none of them randomized.
    :param join: A :class:`~drevalpy.types.enums.Join` or its value. ``"exact"`` requires every
        input to carry the same feature names and units in each view they share. ``"inner"`` keeps
        only the feature names common to all inputs. A unit mismatch raises with either value.
    :param name: Name of the result. Defaults to the input names joined by ``+``,
        such as ``"GDSC2+CTRPv2"``.
    :returns: The concatenated dataset.
    """
    import mudata as md

    from ._resolve import resolve_dataset

    join = Join(join)
    datasets = [resolve_dataset(item) for item in datasets]
    names = _check_inputs(datasets, name)
    _warn_not_carried(datasets)
    responses = [dataset.response for dataset in datasets]
    response = stack_response(responses, names)
    drop_harmonized(response)
    add_shared_auc(response, responses, names)
    modalities = {"response": response}
    modalities.update(_stack_all_views(datasets, names, join))
    uns = merge_uns([dataset.mdata.uns for dataset in datasets], names=names, where="the dataset", skip=_OWN_UNS_KEYS)

    with no_pull_on_update():
        mdata = md.MuData(modalities)
    mdata.obs = _stack_obs(datasets, names).reindex(mdata.obs_names)
    mdata.uns.update(uns)
    return Dataset(mdata, name=name if name is not None else "+".join(names))
