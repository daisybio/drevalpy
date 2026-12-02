"""The ``Tuning`` value: its defaults, its checks and the JSON it records."""

from __future__ import annotations

import pytest

from drevalpy import Tuning
from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric


def test_the_defaults_search_16_trials_on_rmse_with_the_root_seed() -> None:
    assert Tuning() == Tuning(Metric.RMSE, n_trials=16, seed=None)
    assert Tuning().sampler_seed(42) == 42


@pytest.mark.parametrize("n_trials", [0, -1])
def test_fewer_than_one_trial_is_rejected(n_trials: int) -> None:
    with pytest.raises(InvalidInputError, match="n_trials must be at least 1"):
        Tuning(n_trials=n_trials)


def test_a_metric_name_is_looked_up_and_an_unknown_one_is_rejected() -> None:
    assert Tuning(metric="Pearson").metric is Metric.PEARSON
    with pytest.raises(ValueError, match="Unknown metric 'NoSuchMetric'"):
        Tuning(metric="NoSuchMetric")


def test_the_metadata_records_the_resolved_sampler_seed() -> None:
    assert Tuning(Metric.MAE, n_trials=10, seed=5).to_metadata(100) == {"metric": "MAE", "n_trials": 10, "seed": 5}
    assert Tuning().to_metadata(42) == {"metric": "RMSE", "n_trials": 16, "seed": 42}
