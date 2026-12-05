"""The ``Tuning`` value: its defaults, its checks and the JSON it records."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from drevalpy import Tuning
from drevalpy.evaluation import Metric


def test_fewer_than_one_trial_is_rejected() -> None:
    with pytest.raises(ValidationError, match="n_trials"):
        Tuning(n_trials=0)


def test_a_metric_name_is_looked_up_and_an_unknown_one_is_rejected() -> None:
    assert Tuning(metric="Pearson").metric is Metric.PEARSON
    with pytest.raises(ValueError, match="Input should be 'MSE'"):
        Tuning(metric="NoSuchMetric")


def test_the_metadata_records_the_resolved_sampler_seed() -> None:
    assert Tuning(metric=Metric.MAE, n_trials=10, seed=5).to_metadata(100) == {
        "metric": "MAE",
        "n_trials": 10,
        "seed": 5,
    }
    assert Tuning().to_metadata(42) == {"metric": "RMSE", "n_trials": 16, "seed": 42}
