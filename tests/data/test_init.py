"""Tests for the public :mod:`drevalpy.data` surface, ``split`` and the identifier constants."""

from __future__ import annotations

import numpy as np
import pytest
from upath import UPath

from drevalpy import data
from drevalpy.registry.splitter import register as register_splitter
from drevalpy.registry.splitter import splitter_registry
from drevalpy.types import Dataset, Fold
from tests._barrel_surface import DeclaredSurface
from tests.data.splitters._helpers import covered_pairs

EAGER_ORIGINS: dict[str, str] = {
    "load": "drevalpy.data.datasets",
    "synthetic": "drevalpy",
}


class TestDataSurface(DeclaredSurface):
    barrel = data
    origins = EAGER_ORIGINS
    unpinned_names = ("CurveQuality", "add_harmonized_auc", "concat", "split")


def test_curve_quality_and_split_resolve_to_their_defining_modules() -> None:
    from drevalpy.data.quality import CurveQuality
    from drevalpy.data.splitters._split import split

    assert data.CurveQuality is CurveQuality
    assert data.split is split


def test_unknown_name_raises_rather_than_returning_none() -> None:
    with pytest.raises(AttributeError, match="drevalpy.data"):
        getattr(data, "definitely_not_a_real_symbol")  # noqa: B009


def test_split_records_the_split_in_every_fold_and_rejects_an_unknown_mode_including_the_old_lco(
    synthetic_dataset: Dataset,
) -> None:
    folds = data.split(synthetic_dataset, "LSO", n_splits=2, validation_ratio=0.2, seed=7)

    assert {fold.split_mode for fold in folds} == {"LSO"}
    assert [fold.fold_index for fold in folds] == [0, 1]
    assert {(fold.n_splits, fold.validation_ratio, fold.random_state) for fold in folds} == {(2, 0.2, 7)}
    assert {(fold.measure, fold.quality is not None) for fold in folds} == {(synthetic_dataset.measure, True)}
    for mode in ("LXO", "LCO"):
        with pytest.raises(ValueError, match=f"Unknown split mode '{mode}'"):
            data.split(synthetic_dataset, mode)


@pytest.fixture(scope="module")
def low_quality_dataset() -> Dataset:
    return data.synthetic(low_quality_fraction=0.3)


class TestSplitQuality:
    def test_the_default_rule_is_the_one_used_without_an_argument(self, low_quality_dataset: Dataset) -> None:
        implicit = data.split(low_quality_dataset, "LPO", n_splits=2)
        explicit = data.split(low_quality_dataset, "LPO", n_splits=2, quality=data.CurveQuality())
        before = low_quality_dataset.response_matrix.copy()

        assert [f.digest for f in implicit] == [f.digest for f in explicit]
        np.testing.assert_array_equal(low_quality_dataset.response_matrix, before)

    @pytest.mark.parametrize("mode", ["LPO", "LSO", "LDO", "LTO"])
    def test_failed_pairs_are_in_no_fold(self, low_quality_dataset: Dataset, mode: str) -> None:
        passes = data.CurveQuality().mask(low_quality_dataset)
        measured = np.isfinite(low_quality_dataset.response_matrix)
        assert (measured & ~passes).any()

        covered = covered_pairs(data.split(low_quality_dataset, mode, n_splits=2))

        assert not (covered & ~passes).any()

    def test_off_keeps_the_pairs_the_default_rule_drops_and_a_custom_threshold_drops_more(
        self, low_quality_dataset: Dataset
    ) -> None:
        median = float(np.nanmedian(low_quality_dataset.get_response_layer("pEC50")))
        default = covered_pairs(data.split(low_quality_dataset, "LPO", n_splits=2))
        off = covered_pairs(data.split(low_quality_dataset, "LPO", n_splits=2, quality=data.CurveQuality.off()))
        strict = covered_pairs(
            data.split(low_quality_dataset, "LPO", n_splits=2, quality=data.CurveQuality(min_pec50=median))
        )

        np.testing.assert_array_equal(off, np.isfinite(low_quality_dataset.response_matrix))
        assert off.sum() > default.sum()
        assert 0 < strict.sum() < default.sum()

    def test_off_splits_a_dataset_without_quality_layers(self) -> None:
        dataset = data.synthetic()
        for name in dataset.response_layer_names():
            del dataset.response.layers[name]

        folds = data.split(dataset, "LSO", n_splits=2, quality=data.CurveQuality.off())

        assert len(folds) == 2
        with pytest.raises(KeyError):
            data.split(dataset, "LSO", n_splits=2)

    @pytest.mark.parametrize(
        "rule",
        [
            pytest.param(data.CurveQuality.off(), id="off"),
            pytest.param(data.CurveQuality(min_relevance_score=5.0, min_r2=0.9), id="custom"),
        ],
    )
    def test_the_rule_is_recorded_and_round_trips_through_save(
        self, low_quality_dataset: Dataset, rule: data.CurveQuality, tmp_path: UPath
    ) -> None:
        folds = data.split(low_quality_dataset, "LSO", n_splits=2, quality=rule)
        expected = rule.to_metadata()

        folds[0].save(str(tmp_path / "fold.npz"))
        loaded = Fold.load(str(tmp_path / "fold.npz"))

        assert [f.quality for f in folds] == [expected, expected]
        assert loaded.quality == expected

    def test_the_splitter_gets_the_unfiltered_dataset_and_the_rule(self, low_quality_dataset: Dataset) -> None:
        seen: list[tuple[Dataset, data.CurveQuality]] = []

        def plugin(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
            seen.append((dataset, quality))
            return splitter_registry.get("LPO")(dataset, n_splits, validation_ratio, random_state, quality=quality)

        register_splitter("P3_PLUGIN", description="Records what it is given", validation="LPO")(plugin)
        data.split(low_quality_dataset, "P3_PLUGIN", n_splits=2)
        data.split(low_quality_dataset, "P3_PLUGIN", n_splits=2, quality=data.CurveQuality.off())

        assert seen[0][0] is low_quality_dataset
        assert seen[0][1] == data.CurveQuality()
        assert seen[1][1] == data.CurveQuality.off()

    def test_the_labels_a_splitter_records_survive_split_robustness_and_save(
        self, low_quality_dataset: Dataset, tmp_path
    ) -> None:
        from dataclasses import replace

        from drevalpy.execution import robustness
        from drevalpy.types import Fold

        def plugin(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
            folds = splitter_registry.get("LPO")(dataset, n_splits, validation_ratio, random_state, quality=quality)
            return [replace(fold, labels={"pool_fraction": 0.5, "iteration": i}) for i, fold in enumerate(folds)]

        register_splitter("P3_LABELS", description="Labels each fold", validation="LPO")(plugin)
        folds = data.split(low_quality_dataset, "P3_LABELS", n_splits=2)
        folds[1].save(tmp_path / "fold.npz")

        assert [fold.labels for fold in folds] == [{"pool_fraction": 0.5, "iteration": i} for i in range(2)]
        assert robustness(folds[1], 1)[0].labels == folds[1].labels
        assert Fold.load(tmp_path / "fold.npz").labels == folds[1].labels

    def test_a_splitter_that_ignores_the_rule_still_records_it(self, low_quality_dataset: Dataset) -> None:
        def plugin(dataset, n_splits=5, validation_ratio=0.1, random_state=42, *, quality):
            return splitter_registry.get("LPO")(
                dataset, n_splits, validation_ratio, random_state, quality=data.CurveQuality.off()
            )

        register_splitter("P3_IGNORES", description="Ignores the rule", validation="LPO")(plugin)
        folds = data.split(low_quality_dataset, "P3_IGNORES", n_splits=2)

        failed = ~data.CurveQuality().mask(low_quality_dataset)
        assert covered_pairs(folds)[failed].any()
        assert folds[0].quality == data.CurveQuality().to_metadata()
