"""Tests for the Tuning dataclass."""

import pytest

from drevalpy import Tuning
from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric


def test_tuning_defaults():
    """The defaults are RMSE, 16 trials, and no explicit sampler seed."""
    t = Tuning()
    assert t.metric == Metric.RMSE
    assert t.n_trials == 16
    assert t.seed is None


def test_tuning_with_custom_values():
    """Explicit values override the defaults."""
    t = Tuning(metric=Metric.PEARSON, n_trials=8, seed=42)
    assert t.metric == Metric.PEARSON
    assert t.n_trials == 8
    assert t.seed == 42


def test_n_trials_below_1_raises():
    """n_trials must be at least 1."""
    with pytest.raises(InvalidInputError, match="n_trials must be at least 1"):
        Tuning(n_trials=0)

    with pytest.raises(InvalidInputError, match="n_trials must be at least 1"):
        Tuning(n_trials=-1)


def test_metric_lookup_by_string():
    """A string metric name is looked up as a Metric enum value."""
    t = Tuning(metric="Pearson")
    assert t.metric == Metric.PEARSON
    assert isinstance(t.metric, Metric)


def test_unknown_metric_raises():
    """An unknown metric name raises ValueError from the enum lookup."""
    with pytest.raises(ValueError, match="Unknown metric 'NoSuchMetric'"):
        Tuning(metric="NoSuchMetric")


def test_sampler_seed_returns_seed_or_root():
    """sampler_seed returns the explicit seed, or the root when seed is None."""
    assert Tuning(seed=7).sampler_seed(42) == 7
    assert Tuning(seed=None).sampler_seed(42) == 42


def test_to_metadata():
    """to_metadata returns a dict with metric name, n_trials and resolved seed."""
    t = Tuning(metric=Metric.MAE, n_trials=10, seed=5)
    assert t.to_metadata(root=100) == {"metric": "MAE", "n_trials": 10, "seed": 5}

    # When seed is None, it uses the root
    t_no_seed = Tuning(metric=Metric.RMSE, n_trials=16, seed=None)
    assert t_no_seed.to_metadata(root=42) == {"metric": "RMSE", "n_trials": 16, "seed": 42}
