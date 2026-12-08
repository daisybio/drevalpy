"""Drawing values from a search space."""

from __future__ import annotations

import warnings
from typing import Any

import optuna
import pytest
from optuna.trial import FixedTrial

from drevalpy.models.tuning.search_space import (
    MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS,
    default_params,
    draw,
    optuna_grid,
    per_drug_space,
    without_grids,
)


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


class TestGriddedDraw:
    SPEC: dict[str, Any] = {"type": "int", "low": 8, "high": 512, "default": 128, "grid": [64, 128, 256]}

    def test_a_gridded_entry_suggests_an_index_and_returns_the_grid_value(self) -> None:
        trial = optuna.create_study().ask()

        drawn = draw(trial, {"n": self.SPEC})

        assert drawn["n"] in self.SPEC["grid"]
        assert trial.params["n"] == self.SPEC["grid"].index(drawn["n"])

    def test_a_fixed_trial_replay_decodes_the_index(self) -> None:
        assert draw(FixedTrial({"n": 2}), {"n": self.SPEC}) == {"n": 256}

    def test_a_gridded_pow2_entry_returns_the_power(self) -> None:
        spec = {"type": "pow2", "low": 6, "high": 8, "default": 128, "grid": [64, 128, 256]}

        assert draw(FixedTrial({"n": 0}), {"n": spec}) == {"n": 64}


def test_without_grids_drops_only_the_grids() -> None:
    gridded = {"type": "int", "low": 8, "high": 512, "default": 128, "grid": [64, 128]}
    plain = {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5}

    result = without_grids({"a": gridded, "b": plain})

    assert result == {"a": {"type": "int", "low": 8, "high": 512, "default": 128}, "b": plain}
    assert "grid" in gridded
    assert draw(FixedTrial({"a": 300}), {"a": result["a"]}) == {"a": 300}


class TestOptunaGrid:
    def test_a_float_entry_has_no_grid(self) -> None:
        space = {
            "a": {"type": "int", "low": 1, "high": 2, "default": 1},
            "b": {"type": "float", "low": 0, "high": 1, "default": 0},
        }

        assert optuna_grid(space) is None

    def test_a_logarithmic_int_has_no_grid(self) -> None:
        assert optuna_grid({"a": {"type": "int", "low": 1, "high": 8, "log": True, "default": 2}}) is None

    def test_the_values_are_those_optuna_draws(self) -> None:
        space = {
            "fixed": {"type": "fixed", "default": 1},
            "pow2": {"type": "pow2", "low": 9, "high": 11, "default": 1024},
            "int": {"type": "int", "low": 2, "high": 4, "default": 3},
            "cat": {"type": "categorical", "choices": ["a", "b"], "default": "a"},
            "lists": {"type": "categorical", "choices": [[1, 2], [3]], "default": [1, 2]},
            "gridded": {"type": "float", "low": 0.1, "high": 0.9, "default": 0.5, "grid": [0.1, 0.5, 0.9]},
        }

        assert optuna_grid(space) == {
            "pow2": [9, 10, 11],
            "int": [2, 3, 4],
            "cat": ["a", "b"],
            "lists": [0, 1],
            "gridded": [0, 1, 2],
        }

    def test_a_space_of_fixed_entries_has_an_empty_grid(self) -> None:
        assert optuna_grid({"a": {"type": "fixed", "default": 1}}) == {}


class TestPerDrugSpace:
    PREDICTOR = {"type": "float", "low": 0.1, "high": 1.0, "default": 0.5}
    GRIDDED = {"type": "int", "low": 8, "high": 512, "default": 128, "grid": [64, 128, 256]}
    OFF_GRID = {"type": "int", "low": 8, "high": 512, "default": 16, "grid": [64, 32]}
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
            "sample_featurizer.pca[gene_expression].n_components": self.GRIDDED,
            "drug_featurizer.fp.radius": self.CATEGORICAL,
            "sample_featurizer.pca[gene_expression].scale": {"type": "fixed", "default": 0.3},
        }
        assert result.continuous_keys == ("sample_featurizer.pca[gene_expression].scale",)
        assert result.n_configurations == 3 * 2

    def test_the_default_joins_the_sorted_grid(self) -> None:
        key = "sample_featurizer.pca[gene_expression].n_components"

        result = per_drug_space({key: self.OFF_GRID})

        assert result.space[key] == {**self.OFF_GRID, "grid": [16, 32, 64]}
        assert result.n_configurations == 3

    def test_continuous_keys_are_sorted(self) -> None:
        space = {"sample_featurizer.b.x": self.CONTINUOUS, "drug_featurizer.a.y": self.CONTINUOUS}

        assert per_drug_space(space).continuous_keys == ("drug_featurizer.a.y", "sample_featurizer.b.x")

    def test_a_predictor_only_space_has_one_configuration(self) -> None:
        result = per_drug_space({"predictor.ridge.alpha": self.GRIDDED})

        assert result.space == {"predictor.ridge.alpha": without_grids({"x": self.GRIDDED})["x"]}
        assert result.continuous_keys == ()
        assert result.n_configurations == 1

    def test_an_empty_space_has_one_configuration(self) -> None:
        result = per_drug_space({})

        assert (result.space, result.continuous_keys, result.n_configurations) == ({}, (), 1)

    def test_the_limit_is_a_hundred_configurations(self) -> None:
        assert MAX_PER_DRUG_FEATURIZER_CONFIGURATIONS == 100


_DEFAULTS_SPACE: dict[str, Any] = {
    "fixed": {"type": "fixed", "default": 3},
    "int": {"type": "int", "low": 10, "high": 20, "default": 15},
    "log_int": {"type": "int", "low": 1, "high": 1000, "log": True, "default": 30},
    "float": {"type": "float", "low": 0.1, "high": 0.9, "default": 0.2},
    "log_float": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True, "default": 1e-3},
    "categorical": {"type": "categorical", "choices": ["linear", "rbf", "poly"], "default": "rbf"},
    "lists": {"type": "categorical", "choices": [[32, 16], [128, 64]], "default": [128, 64]},
    "pow2": {"type": "pow2", "low": 3, "high": 8, "default": 64},
    "grid": {"type": "int", "low": 1, "high": 10, "grid": [2, 4, 8], "default": 4},
}


class TestDefaultParams:
    def test_replaying_the_default_params_draws_the_defaults_of_every_kind(self) -> None:
        params = default_params(_DEFAULTS_SPACE)

        assert params is not None
        assert "fixed" not in params
        assert params["pow2"] == 6
        assert params["grid"] == 1
        assert params["lists"] == 1
        drawn = draw(FixedTrial(params), _DEFAULTS_SPACE)
        assert drawn == {name: spec["default"] for name, spec in _DEFAULTS_SPACE.items()}

    @pytest.mark.parametrize(
        "spec",
        [
            {"type": "int", "low": 1, "high": 5, "default": 9},
            {"type": "float", "low": 0.1, "high": 0.5, "default": 0.9},
            {"type": "categorical", "choices": ["a", "b"], "default": "c"},
            {"type": "pow2", "low": 3, "high": 5, "default": 100},
            {"type": "pow2", "low": 3, "high": 5, "default": 128},
            {"type": "int", "low": 1, "high": 5, "grid": [1, 2], "default": 3},
        ],
        ids=["int", "float", "categorical", "pow2-not-a-power", "pow2-out-of-range", "grid"],
    )
    def test_a_default_a_trial_cannot_draw_gives_none(self, spec) -> None:
        assert default_params({"param": spec}) is None

    def test_a_space_of_fixed_entries_has_no_params(self) -> None:
        assert default_params({"epochs": {"type": "fixed", "default": 3}}) == {}
