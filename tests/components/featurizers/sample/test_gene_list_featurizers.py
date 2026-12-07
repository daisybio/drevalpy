"""The shipped gene-list featurizers: one concrete featurizer per gene list of the ``gene_expression`` view."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.components.featurizers.sample import gene_list_featurizers
from drevalpy.components.featurizers.sample.gene_list import GeneListFeaturizer
from drevalpy.components.featurizers.sample.gene_lists import GENE_LISTS_BY_VIEW, resolve_gene_list
from drevalpy.registry.featurizer import featurizer_registries, register
from drevalpy.types.data.feature_source import Side
from tests._feature_source import MockFeatureSource

CONCRETE = [
    member
    for _, member in inspect.getmembers(gene_list_featurizers, inspect.isclass)
    if issubclass(member, GeneListFeaturizer) and member is not GeneListFeaturizer
]


def test_every_gene_list_of_the_expression_view_has_exactly_one_featurizer() -> None:
    lists = sorted(cls.gene_list for cls in CONCRETE)

    assert lists == sorted(GENE_LISTS_BY_VIEW["gene_expression"])


@pytest.mark.parametrize("cls", CONCRETE, ids=lambda cls: cls.__name__)
def test_a_featurizer_keeps_the_genes_of_its_list_in_list_order(cls: type[GeneListFeaturizer]) -> None:
    genes = resolve_gene_list(cls.gene_list)
    source = MockFeatureSource(
        features={"s": {"gene_expression": np.arange(len(genes) + 1, dtype=np.float32)}},
        meta_info={"gene_expression": ("EXTRA", *reversed(genes))},
    )
    ids = np.array(["s"])

    featurizer = cls(standardize=False, arcsinh=False).fit(source, FitEntities(ids))

    assert featurizer.transform(source, ids).blocks["gene_expression"].feature_names == genes


@pytest.mark.parametrize("cls", CONCRETE, ids=lambda cls: cls.__name__)
def test_a_featurizer_is_registered_under_its_name_and_takes_no_list_option(cls: type[GeneListFeaturizer]) -> None:
    registered = [name for name, registered_cls in featurizer_registries[Side.SAMPLE].items() if registered_cls is cls]

    assert len(registered) == 1
    assert list(cls.get_hyperparameter_space()) == ["standardize", "minmax_scale"]
    with pytest.raises(TypeError, match="gene_list"):
        cls(gene_list="landmark_genes")  # type: ignore[call-arg]


def test_the_abstract_featurizer_cannot_be_built_or_registered() -> None:
    with pytest.raises(TypeError, match="abstract"):
        GeneListFeaturizer()  # type: ignore[abstract]
    with pytest.raises(ValueError, match="does not implement gene_list"):
        register("noList", side=Side.SAMPLE, description="Names no list.")(GeneListFeaturizer)
