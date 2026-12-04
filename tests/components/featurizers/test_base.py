"""Registry-wide checks of what every built-in featurizer declares on the ``Featurizer`` interface."""

from __future__ import annotations

import pytest

from drevalpy.models.config.featurizer import requires_explicit_view
from drevalpy.registry.featurizer import featurizer_registries
from drevalpy.registry.featurizer import get as get_featurizer
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import FeatureSource, Side

_PROBE_VIEW = "gene_expression"


def _config(name: str, side: Side) -> dict[str, object]:
    cls = get_featurizer(name, side)
    config: dict[str, object] = dict(cls.default_hyperparameters())
    if requires_explicit_view(cls):
        config["view"] = _PROBE_VIEW
    return config


_LEAVES = [
    pytest.param(side, name, id=f"{side}-{name}")
    for side, registry in featurizer_registries.items()
    for name in registry.names()
    if name != "concatFeaturizers"
]


@pytest.mark.parametrize(("side", "name"), _LEAVES)
def test_every_featurizer_reports_its_views(side: Side, name: str) -> None:
    views = get_featurizer(name, side).views(_config(name, side))
    assert isinstance(views, tuple)
    assert all(isinstance(view, str) and view.strip() for view in views)


@pytest.mark.parametrize(
    ("name", "side", "required"),
    [
        ("view", Side.SAMPLE, True),
        ("pca", Side.SAMPLE, True),
        ("scaledGeneExpression", Side.SAMPLE, False),
        ("oneHot", Side.SAMPLE, False),
        ("view", Side.DRUG, False),
    ],
)
def test_only_view_parameterized_featurizers_require_an_explicit_view(name: str, side: Side, required: bool) -> None:
    cls = get_featurizer(name, side)
    assert requires_explicit_view(cls) is required
    if required:
        assert cls.views({"view": "mutations"}) == ("mutations",)


#: Built-in literature featurizers, the sample ones first.
_LITERATURE = (
    "geneList",
    "pathways",
    "dipkGeneExpression",
    "pharmaFormerGeneExpression",
    "sparsegoOntology",
    "molirOmics",
    "superfeltrOmics",
    "view",
    "pca",
    "molgnet",
    "bpePharmaformer",
    "smilesvec",
    "drugGraph",
)


def _side(name: str) -> Side:
    return Side.SAMPLE if name in featurizer_registries[Side.SAMPLE] else Side.DRUG


#: Featurizers whose views the synthetic fixture deliberately does not carry: ``bionic``
#: reaches for an S3 artifact CI cannot download.
_NO_FIXTURE_SOURCE = {"bionic"}


@pytest.mark.parametrize("name", _LITERATURE)
def test_literature_featurizer_views_exist_in_the_fixture(name: str, synthetic_dataset: Dataset) -> None:
    if name in _NO_FIXTURE_SOURCE:
        pytest.skip(f"{name} reads views the fixture cannot supply")
    side = _side(name)
    cls = get_featurizer(name, side)
    source = FeatureSource(synthetic_dataset, side)
    views = cls.views(_config(name, side))
    if not views:
        pytest.skip(f"{name} reads no view")
    present = all(view in source for view in views)
    from_source = bool(cls.source_views) and all(view in source for view in cls.source_views)
    assert present or from_source, f"{name} reads {views} (source views {cls.source_views}), absent from the fixture"
