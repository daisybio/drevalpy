"""Tests for the knowledge-based sample featurizers: BIONIC PPI, pathways and SparseGO ontology."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from drevalpy.components.featurizers._dense import FeatureMismatchError
from drevalpy.components.featurizers.featurizer import FitEntities
from drevalpy.components.featurizers.sample import pathways
from drevalpy.components.featurizers.sample.bionic import (
    BionicSampleFeaturizer,
    _aggregate_ppi_for_sample,
)
from drevalpy.components.featurizers.sample.pathways import PathwaysSampleFeaturizer
from drevalpy.components.featurizers.sample.sparsego_ontology import SparseGOOntologyFeaturizer
from drevalpy.errors import NotFittedError
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.feature_source import FeatureSource
from drevalpy.types.data.views import SPARSEGO_KEY
from tests._feature_source import MockFeatureSource
from tests._round_trip import pickle_round_trip
from tests.models.synthetic_fixtures import synthetic_model_dataset_gene_expression_fingerprints

_GENE_NAMES = ("g_high", "g_mid", "g_low")
_EXPR_ROW = np.array([3.0, 2.0, 1.0])
_PPI_LOOKUP = {
    "g_high": np.array([1.0, 5.0], dtype=np.float32),
    "g_mid": np.array([3.0, 1.0], dtype=np.float32),
    "g_low": np.array([100.0, 100.0], dtype=np.float32),
}


def test_hyperparameter_space_and_default_gene_add_num() -> None:
    assert set(BionicSampleFeaturizer.get_hyperparameter_space()) == {"gene_add_num", "aggregation"}
    assert BionicSampleFeaturizer().settings["gene_add_num"] == 256


def _aggregate(expr, names, eligible, lookup=_PPI_LOOKUP, *, gene_add_num=2, embed_dim=2, aggregation="mean"):
    return _aggregate_ppi_for_sample(
        expr,
        names,
        eligible,
        lookup,
        gene_add_num=gene_add_num,
        embed_dim=embed_dim,
        aggregation=aggregation,
    )


def test_an_unknown_aggregation_is_rejected() -> None:
    with pytest.raises(ValueError, match="'unrecognised' is not a valid Aggregation"):
        BionicSampleFeaturizer(aggregation="unrecognised")


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [("mean", [2.0, 3.0]), ("max", [3.0, 5.0]), ("sum", [4.0, 6.0])],
)
def test_aggregate_selects_the_top_expressed_eligible_genes(aggregation: str, expected: list[float]) -> None:
    vector = _aggregate(_EXPR_ROW, _GENE_NAMES, {"g_high", "g_mid"}, aggregation=aggregation)

    np.testing.assert_allclose(vector, expected)
    assert vector.dtype == np.float32


def test_aggregate_budget_ties_and_empty_eligibility() -> None:
    np.testing.assert_allclose(_aggregate(_EXPR_ROW, _GENE_NAMES, set(_GENE_NAMES), gene_add_num=1), [1.0, 5.0])
    np.testing.assert_allclose(_aggregate(_EXPR_ROW, _GENE_NAMES, set()), [0.0, 0.0])
    lookup = {name: np.array([float(i)], dtype=np.float32) for i, name in enumerate("abcd")}
    tie = _aggregate(np.zeros(4), tuple("abcd"), set("abcd"), lookup, embed_dim=1)
    np.testing.assert_allclose(tie, [0.5])


def _sample_source(dataset: Dataset) -> FeatureSource:
    return FeatureSource(dataset, "sample")


def test_bionic_reads_the_bionic_features_view_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    import drevalpy.components.featurizers.sample.bionic as bionic_module

    def no_ppi() -> None:
        raise AssertionError("the source holds bionic_features")

    monkeypatch.setattr(bionic_module, "_load_ppi_data", no_ppi)
    source = MockFeatureSource(
        features={"cl1": {"bionic_features": np.array([0.1, 0.2])}, "cl2": {"bionic_features": np.array([0.3, 0.4])}},
        meta_info={"bionic_features": ["e0", "e1"]},
    )
    ids = np.array(["cl1", "cl2"], dtype=str)

    featurizer = BionicSampleFeaturizer().fit(source, FitEntities(ids))
    result = featurizer.transform(source, ids)

    np.testing.assert_allclose(result.concatenate(), [[0.1, 0.2], [0.3, 0.4]], rtol=1e-6)
    assert result.blocks["bionic_features"].feature_names == ("e0", "e1")


def test_bionic_computes_from_gene_expression_when_the_view_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    import drevalpy.components.featurizers.sample.bionic as bionic_module

    ppi = (np.array([[1.0, 5.0], [3.0, 1.0]], dtype=np.float32), ["g_high", "g_mid"], {"g_high", "g_mid"})
    monkeypatch.setattr(bionic_module, "_load_ppi_data", lambda: ppi)
    source = MockFeatureSource(
        features={"cl1": {"gene_expression": np.array([3.0, 2.0])}, "cl2": {"gene_expression": np.array([1.0, 4.0])}},
        meta_info={"gene_expression": ["g_high", "g_mid"]},
    )
    ids = np.array(["cl1", "cl2"], dtype=str)

    result = pickle_round_trip(BionicSampleFeaturizer(gene_add_num=1).fit(source, FitEntities(ids))).transform(
        source, ids
    )

    np.testing.assert_allclose(result.concatenate(), [[1.0, 5.0], [3.0, 1.0]])
    assert result.blocks["bionic_features"].feature_names is None


def test_bionic_compute_aggregates_per_sample_and_needs_feature_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import drevalpy.components.featurizers.sample.bionic as bionic_module

    ppi = (np.array([[1.0, 5.0], [3.0, 1.0]], dtype=np.float32), ["g_high", "g_mid"], {"g_high", "g_mid"})
    monkeypatch.setattr(bionic_module, "_load_ppi_data", lambda: ppi)
    named = MockFeatureSource(
        features={"cl1": {"gene_expression": np.array([3.0, 2.0])}, "cl2": {"gene_expression": np.array([1.0, 4.0])}},
        meta_info={"gene_expression": ["g_high", "g_mid"]},
    )

    matrix = BionicSampleFeaturizer().compute(named, np.array(["cl1", "cl2"], dtype=str))

    assert matrix.shape == (2, 2)
    np.testing.assert_allclose(matrix[0], [2.0, 3.0])
    nameless = MockFeatureSource(features={"cl1": {"gene_expression": np.array([1.0, 2.0])}})
    with pytest.raises(ValueError, match="must provide feature names"):
        BionicSampleFeaturizer().compute(nameless, np.array(["cl1"], dtype=str))


def test_load_ppi_data_reads_the_features_gene_names_and_selection_from_the_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import drevalpy.components.featurizers.sample.bionic as bionic_module

    files = {
        "human_ppi_features.tsv": "gene\tf0\tf1\nTP53\t0.5\t1.5\nEGFR\t2\t3\n",
        "gene_list_sel.txt": "TP53\n\n  KRAS  \nEGFR\n",
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    requested: list[str] = []

    def get_artifact(name: str) -> Path:
        requested.append(name)
        return tmp_path / name

    monkeypatch.setattr(bionic_module, "get_artifact", get_artifact)

    ppi_features, ppi_gene_names, gene_list_sel = bionic_module._load_ppi_data()

    assert sorted(requested) == sorted(files)
    assert ppi_features.dtype == np.float64
    np.testing.assert_array_equal(ppi_features, [[0.5, 1.5], [2.0, 3.0]])
    assert ppi_gene_names == ["TP53", "EGFR"]
    assert gene_list_sel == {"TP53", "KRAS", "EGFR"}


@pytest.mark.network
def test_load_ppi_data_returns_features_gene_names_and_selection() -> None:
    from drevalpy.components.featurizers.sample.bionic import _load_ppi_data

    ppi_features, ppi_gene_names, gene_list_sel = _load_ppi_data()

    assert ppi_features.ndim == 2
    assert len(ppi_gene_names) == ppi_features.shape[0]
    assert gene_list_sel


def test_unfitted_pathways_featurizer() -> None:
    with pytest.raises(NotFittedError, match="must be fit before transform"):
        PathwaysSampleFeaturizer().transform(MockFeatureSource(features={}), np.array(["cl1"]))


def test_run_gsva_downloads_the_gene_sets_when_the_dataset_has_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import gseapy

    cached = tmp_path / "c2.gmt"
    cached.write_text("SET_A\tcached\tG1\tG2\n", encoding="utf-8")
    monkeypatch.setattr(pathways, "get_precily_gmt", lambda: cached)
    seen: list[str] = []

    def failing_gsva(*, gene_sets: str, **_kwargs: object) -> None:
        seen.append(Path(gene_sets).read_text(encoding="utf-8"))
        raise RuntimeError("stop after reading the gene sets")

    monkeypatch.setattr(gseapy, "gsva", failing_gsva)
    source = MockFeatureSource(features={"cl1": {"gene_expression": np.array([1.0, 2.0])}})
    source.feature_names = lambda view: ["G1", "G2"]  # type: ignore[method-assign]
    featurizer = PathwaysSampleFeaturizer()

    with pytest.raises(RuntimeError, match="stop after reading"):
        featurizer._run_gsva(source, np.array(["cl1"]))

    assert seen == ["SET_A\tcached\tG1\tG2\n"]
    assert featurizer._gmt_text == seen[0]


def test_run_gsva_prefers_the_gene_sets_stored_in_the_dataset(
    synthetic_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gseapy

    def no_download() -> Path:
        raise AssertionError("the dataset carries pathways_gmt")

    def failing_gsva(**_kwargs: object) -> None:
        raise RuntimeError("stop")

    monkeypatch.setattr(pathways, "get_precily_gmt", no_download)
    monkeypatch.setattr(gseapy, "gsva", failing_gsva)
    featurizer = PathwaysSampleFeaturizer()
    source = _sample_source(synthetic_dataset)

    with pytest.raises(RuntimeError, match="stop"):
        featurizer._run_gsva(source, synthetic_dataset.sample_ids[:3])

    assert featurizer._gmt_text == str(synthetic_dataset.mdata.uns["pathways_gmt"])


def test_run_gsva_requires_gene_expression_feature_names(synthetic_dataset: Dataset) -> None:
    class _NamelessSource(FeatureSource):
        def feature_names(self, name: str) -> None:
            return None

    featurizer = PathwaysSampleFeaturizer()
    source = _NamelessSource(synthetic_dataset, "sample")

    with pytest.raises(ValueError, match="must provide feature names"):
        featurizer._run_gsva(source, synthetic_dataset.sample_ids[:2])


def test_run_gsva_removes_its_temporary_gmt_file_when_gsva_fails(
    synthetic_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gseapy

    seen: list[Path] = []

    def failing_gsva(*, gene_sets: str, **_kwargs: object) -> None:
        seen.append(Path(gene_sets))
        assert seen[0].read_text(encoding="utf-8") == str(synthetic_dataset.mdata.uns["pathways_gmt"])
        raise RuntimeError("gsva exploded")

    monkeypatch.setattr(gseapy, "gsva", failing_gsva)
    source = _sample_source(synthetic_dataset)

    with pytest.raises(RuntimeError, match="gsva exploded"):
        PathwaysSampleFeaturizer()._run_gsva(source, synthetic_dataset.sample_ids[:3])

    assert len(seen) == 1
    assert not seen[0].exists()


def test_run_gsva_scores_a_sample_gsva_dropped_as_zeros_and_orders_columns_by_the_schema(
    synthetic_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gseapy
    import pandas as pd

    ids = synthetic_dataset.sample_ids[:3]
    scored = pd.DataFrame(
        {
            "Name": [ids[0], ids[0], ids[2], ids[2]],
            "Term": ["P_B", "P_A", "P_B", "P_A"],
            "ES": [0.25, 0.5, -0.75, -1.0],
        }
    )
    monkeypatch.setattr(gseapy, "gsva", lambda **_kwargs: type("Result", (), {"res2d": scored})())
    featurizer = PathwaysSampleFeaturizer()
    featurizer._pathway_names = ("P_B", "P_A")

    scores = featurizer._run_gsva(_sample_source(synthetic_dataset), ids)

    np.testing.assert_array_equal(scores, [[0.25, 0.5], [0.0, 0.0], [-0.75, -1.0]])
    assert scores.dtype == np.float32


class TestGSVAIntegration:
    pytestmark = pytest.mark.slow

    def test_fit_then_transform_returns_pathway_scores(self, synthetic_dataset: Dataset, monkeypatch) -> None:
        source = _sample_source(synthetic_dataset)
        sample_ids = synthetic_dataset.sample_ids[:6]
        featurizer = PathwaysSampleFeaturizer()

        featurizer.fit(source, FitEntities(sample_ids))
        result = featurizer.transform(source, sample_ids)

        assert result.concatenate().shape[0] == len(sample_ids)
        assert result.concatenate().shape[1] > 0
        assert result.concatenate().dtype == np.float32
        names = result.blocks["pathways"].feature_names
        assert names is not None and len(names) == result.concatenate().shape[1]
        assert featurizer.transform(source, np.array([], dtype=str)).concatenate().shape == (0, len(names))
        requested = synthetic_dataset.sample_ids[:7]
        expected = featurizer.transform(source, requested).concatenate()
        restored = pickle_round_trip(featurizer)
        monkeypatch.setitem(synthetic_dataset.mdata.uns, "pathways_gmt", "invalid replacement")
        restored_result = restored.transform(source, requested)
        np.testing.assert_allclose(restored_result.concatenate(), expected)
        assert restored_result.blocks["pathways"].feature_names == names

        restored._pathway_names = ("absent_from_fitted_gene_sets", *names[1:])
        with pytest.raises(ValueError, match="missing pathways"):
            restored.transform(source, requested)

    def test_fit_without_dataset_gene_sets_uses_the_cached_download(
        self, synthetic_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        gmt = tmp_path / "c2.gmt"
        gmt.write_text(str(synthetic_dataset.mdata.uns["pathways_gmt"]), encoding="utf-8")
        monkeypatch.delitem(synthetic_dataset.mdata.uns, "pathways_gmt")
        monkeypatch.setattr(pathways, "get_precily_gmt", lambda: gmt)
        source = _sample_source(synthetic_dataset)
        sample_ids = synthetic_dataset.sample_ids[:6]

        featurizer = PathwaysSampleFeaturizer().fit(source, FitEntities(sample_ids))

        assert featurizer.transform(source, sample_ids).concatenate().shape == (6, 2)


def test_transform_of_unseen_samples_recomputes_gsva(
    synthetic_dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _sample_source(synthetic_dataset)
    fit_ids = synthetic_dataset.sample_ids[:2]
    featurizer = PathwaysSampleFeaturizer()
    featurizer._fit_scores = np.zeros((2, 3), dtype=np.float32)
    featurizer._fit_ids = fit_ids

    calls: list[int] = []

    def _fake_run_gsva(_source, entity_ids):
        calls.append(len(entity_ids))
        return np.ones((len(entity_ids), 3), dtype=np.float32)

    monkeypatch.setattr(featurizer, "_run_gsva", _fake_run_gsva)

    matrix = featurizer.transform(source, np.array([*fit_ids, synthetic_dataset.sample_ids[5]])).concatenate()

    assert calls == [3]
    assert matrix.shape == (3, 3)
    np.testing.assert_array_equal(matrix[:2], featurizer._fit_scores)
    np.testing.assert_array_equal(matrix[2], np.ones(3))


def test_transform_of_known_samples_reuses_fitted_scores_and_emits_one_block(synthetic_dataset: Dataset) -> None:
    source = _sample_source(synthetic_dataset)
    fit_ids = synthetic_dataset.sample_ids[:2]
    featurizer = PathwaysSampleFeaturizer()
    featurizer._fit_scores = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    featurizer._fit_ids = fit_ids

    result = featurizer.transform(source, np.array([fit_ids[1], fit_ids[0]]))

    np.testing.assert_allclose(result.concatenate(), [[3.0, 4.0], [1.0, 2.0]])
    assert set(result.blocks) == {"pathways"}
    assert result.blocks["pathways"].feature_names is None


def _source() -> MockFeatureSource:
    return MockFeatureSource(
        {"cl1": {"gene_expression": np.array([1.0, 2.0]), "mutations": np.array([0.0, 1.0])}},
        meta_info={"gene_expression": ["a", "b"], "mutations": ["a", "b"]},
    )


def _with_ontology() -> MockFeatureSource:
    features = _source()
    features._meta_info[SPARSEGO_KEY] = _metadata()
    return features


_CL1 = np.array(["cl1"])


def test_sparsego_ontology_emits_active_block_and_round_trips_through_pickle() -> None:
    features = _with_ontology()
    featurizer = SparseGOOntologyFeaturizer().fit(features, FitEntities(_CL1))
    block = featurizer.transform(features, _CL1).blocks["gene_expression"]
    assert block.annotations is not None
    assert block.annotations["ontology_gene_order"] == ("a", "b")
    np.testing.assert_allclose(pickle_round_trip(featurizer).transform(features, _CL1).concatenate(), block.values)


def test_sparsego_mutations_input_type_reads_the_mutations_view() -> None:
    features = _with_ontology()
    featurizer = SparseGOOntologyFeaturizer(input_type="mutations").fit(features, FitEntities(_CL1))

    blocks = featurizer.transform(features, _CL1).blocks

    assert set(blocks) == {"mutations"}
    np.testing.assert_allclose(blocks["mutations"].values, [[0.0, 1.0]])


def test_sparsego_rejects_unknown_input_type_and_unfitted_use() -> None:
    with pytest.raises(ValueError, match="not a valid InputType"):
        SparseGOOntologyFeaturizer(input_type="methylation")
    with pytest.raises(ValueError, match="ontology metadata is missing"):
        SparseGOOntologyFeaturizer().fit(_source(), FitEntities(_CL1))
    with pytest.raises(NotFittedError, match="must be fit before transform"):
        SparseGOOntologyFeaturizer().transform(_source(), _CL1)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"input_type": "mutations"}, "mutations"),
        ({"input_type": "expression"}, "gene_expression"),
        ({}, "gene_expression"),
    ],
)
def test_sparsego_blocks_and_views_follow_the_configured_input_type(config, expected: str) -> None:
    assert list(SparseGOOntologyFeaturizer.output_blocks(config)) == [expected]
    assert SparseGOOntologyFeaturizer.views(config) == (expected,)


def test_sparsego_checks_usability_on_the_active_view() -> None:
    features = MockFeatureSource(
        {
            "cl1": {"gene_expression": np.array([1.0, 2.0]), "mutations": np.array([np.nan, np.nan])},
            "cl2": {"gene_expression": np.array([np.nan, np.nan]), "mutations": np.array([0.0, 1.0])},
        }
    )
    ids = np.array(["cl1", "cl2"])

    np.testing.assert_array_equal(SparseGOOntologyFeaturizer().valid_mask(features, ids), [True, False])
    np.testing.assert_array_equal(
        SparseGOOntologyFeaturizer(input_type="mutations").valid_mask(features, ids), [False, True]
    )


def test_ontology_order_controls_values_and_names_and_missing_genes_fail() -> None:
    source = _with_ontology()
    source._meta_info["gene_expression"] = ["b", "a"]
    result = SparseGOOntologyFeaturizer().fit(source, FitEntities(_CL1)).transform(source, _CL1)
    np.testing.assert_array_equal(result.concatenate(), [[2.0, 1.0]])
    assert result.blocks["gene_expression"].feature_names == ("a", "b")

    source._meta_info["gene_expression"] = ["a", "unrelated"]
    with pytest.raises(FeatureMismatchError, match="missing 1 of the 2 features"):
        SparseGOOntologyFeaturizer().fit(source, FitEntities(_CL1)).transform(source, _CL1)


def test_ontology_needs_named_input_features() -> None:
    source = _with_ontology()
    featurizer = SparseGOOntologyFeaturizer().fit(source, FitEntities(_CL1))
    del source._meta_info["gene_expression"]

    with pytest.raises(ValueError, match="SparseGO requires named input features"):
        featurizer.transform(source, _CL1)


def _metadata() -> dict[str, Any]:
    return {
        "layer_connections": [np.array([["term", "a"]])],
        "gene2id_mapping_ont": {"a": 0, "b": 1},
        "ontology_gene_order": ("a", "b"),
    }


def test_fit_resolves_the_metadata_of_the_source() -> None:
    features = _with_ontology()

    block = (
        SparseGOOntologyFeaturizer()
        .fit(features, FitEntities(_CL1))
        .transform(features, _CL1)
        .blocks["gene_expression"]
    )

    assert block.annotations is not None
    assert block.annotations["gene2id_mapping_ont"] == {"a": 0, "b": 1}
    connections = block.annotations["layer_connections"]
    assert isinstance(connections, list)
    np.testing.assert_array_equal(connections[0], np.array([["term", "a"]]))


def test_fit_needs_usable_metadata() -> None:
    incomplete = MockFeatureSource({}, meta_info={SPARSEGO_KEY: {"unrelated": 2}})
    dataset = synthetic_model_dataset_gene_expression_fingerprints()

    for source in (_source(), incomplete, _sample_source(dataset)):
        with pytest.raises(ValueError, match="ontology metadata is missing"):
            SparseGOOntologyFeaturizer().fit(source, FitEntities(_CL1))


def test_fit_reads_the_metadata_stored_in_mdata_uns() -> None:
    dataset = synthetic_model_dataset_gene_expression_fingerprints()
    dataset.mdata.uns[SPARSEGO_KEY] = _metadata()

    SparseGOOntologyFeaturizer().fit(_sample_source(dataset), FitEntities(_CL1))
