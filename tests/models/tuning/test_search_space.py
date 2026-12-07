"""Drawing values from a search space."""

from __future__ import annotations

import warnings

import optuna
import pytest
from optuna.trial import FixedTrial

from drevalpy.models.tuning.search_space import MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS, draw, per_drug_space


class TestDraw:
    @pytest.mark.parametrize(
        ("spec", "is_in_range"),
        [
            pytest.param({"type": "int", "low": 10, "high": 20, "default": 15}, lambda v: 10 <= v <= 20, id="int"),
            pytest.param(
                {"type": "float", "low": 0.1, "high": 0.9, "default": 0.2},
                lambda v: 0.1 <= v <= 0.9,
                id="float",
            ),
            pytest.param(
                {"type": "float", "low": 0.001, "high": 10.0, "log": True, "default": 1.0},
                lambda v: 0.001 <= v <= 10.0,
                id="log-float",
            ),
            pytest.param(
                {"type": "categorical", "choices": ["linear", "rbf", "poly"], "default": "rbf"},
                lambda v: v in {"linear", "rbf", "poly"},
                id="categorical",
            ),
            pytest.param({"type": "pow2", "low": 3, "high": 5, "default": 16}, lambda v: v in {8, 16, 32}, id="pow2"),
        ],
    )
    def test_each_spec_kind_draws_inside_its_own_domain(self, spec, is_in_range) -> None:
        trial = optuna.create_study().ask()

        drawn = draw(trial, {"param": spec})

        assert is_in_range(drawn["param"])

    def test_a_fixed_entry_keeps_its_default_without_asking_the_trial(self) -> None:
        trial = optuna.create_study().ask()

        drawn = draw(trial, {"epochs": {"type": "fixed", "default": 3}})

        assert drawn == {"epochs": 3}
        assert trial.params == {}

    def test_list_valued_choices_are_drawn_whole_and_without_an_optuna_warning(self) -> None:
        choices = [[32, 16, 8, 4], [128, 64, 32], [16, 8, 4]]
        spec = {"type": "categorical", "choices": choices, "default": choices[0]}
        trial = optuna.create_study().ask()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            drawn = draw(trial, {"units_per_layer": spec})

        assert drawn["units_per_layer"] in choices

    def test_replaying_the_sampled_params_gives_the_drawn_values(self) -> None:
        merged = {
            "predictor.randomForest.n_estimators": {"type": "int", "low": 10, "high": 20, "default": 15},
            "drug_featurizer.fingerprints.n_bits": {"type": "pow2", "low": 9, "high": 11, "default": 2048},
        }
        trial = optuna.create_study().ask()

        drawn = draw(trial, merged)

        assert set(drawn) == set(merged)
        assert draw(FixedTrial(trial.params), merged) == drawn

    def test_an_unknown_type_is_rejected(self) -> None:
        with pytest.raises(
            ValueError, match="Unknown hyperparameter type 'nope'. Available: fixed, int, float, categorical, pow2"
        ):
            draw(optuna.create_study().ask(), {"param": {"type": "nope"}})


def test_draw_ignores_the_grid_of_an_entry() -> None:
    spec = {"type": "int", "low": 8, "high": 512, "default": 128, "grid": [64, 128]}

    drawn = draw(FixedTrial({"n": 300}), {"n": spec})

    assert drawn == {"n": 300}


class TestPerDrugSpace:
    PREDICTOR = {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5}
    GRIDDED = {"type": "int", "low": 8, "high": 512, "default": 128, "grid": [64, 128, 256]}
    CATEGORICAL = {"type": "categorical", "choices": [1, 2], "default": 1}
    CONTINUOUS = {"type": "float", "low": 0.1, "high": 0.9, "default": 0.3}

    def test_each_entry_kind_is_narrowed_by_its_slot_and_type(self) -> None:
        space = {
            "predictor.ridge.alpha": self.PREDICTOR,
            "sample_featurizer.pca[gene_expression].n_components": self.GRIDDED,
            "drug_featurizer.fp.radius": self.CATEGORICAL,
            "sample_featurizer.pca[gene_expression].scale": self.CONTINUOUS,
        }

        result = per_drug_space(space)

        assert result.space == {
            "predictor.ridge.alpha": self.PREDICTOR,
            "sample_featurizer.pca[gene_expression].n_components": {
                "type": "categorical",
                "choices": [64, 128, 256],
                "default": 128,
            },
            "drug_featurizer.fp.radius": self.CATEGORICAL,
            "sample_featurizer.pca[gene_expression].scale": {"type": "fixed", "default": 0.3},
        }
        assert result.continuous_keys == ("sample_featurizer.pca[gene_expression].scale",)
        assert result.n_configurations == 3 * 2

    def test_continuous_keys_are_sorted(self) -> None:
        space = {"sample_featurizer.b.x": self.CONTINUOUS, "drug_featurizer.a.y": self.CONTINUOUS}

        assert per_drug_space(space).continuous_keys == ("drug_featurizer.a.y", "sample_featurizer.b.x")

    def test_a_predictor_only_space_has_one_configuration(self) -> None:
        result = per_drug_space({"predictor.ridge.alpha": self.GRIDDED})

        assert result.space == {"predictor.ridge.alpha": self.GRIDDED}
        assert result.continuous_keys == ()
        assert result.n_configurations == 1

    def test_an_empty_space_has_one_configuration(self) -> None:
        result = per_drug_space({})

        assert (result.space, result.continuous_keys, result.n_configurations) == ({}, (), 1)

    def test_the_limit_is_a_hundred_configurations(self) -> None:
        assert MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS == 100
