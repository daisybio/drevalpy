"""Tests for the NaN-share warning that featurizers and predictors share."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from drevalpy.components._nan_threshold import warn_if_above_nan_threshold


class _Owner:
    nan_threshold = 0.2


@pytest.mark.parametrize(
    ("valid", "warns"),
    [([True, True, False], True), ([True, True, True, True, False], False), ([], False)],
)
def test_the_warning_names_the_owner_and_step_and_follows_the_threshold(
    caplog: pytest.LogCaptureFixture, valid: list[bool], warns: bool
) -> None:
    with caplog.at_level(logging.WARNING, logger="drevalpy"):
        warn_if_above_nan_threshold(_Owner(), np.array(valid, dtype=bool), "fit")

    assert ("_Owner.fit: 33% of inputs are invalid (threshold: 20%)" in caplog.text) is warns
