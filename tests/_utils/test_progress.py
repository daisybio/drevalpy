"""Tests for :mod:`drevalpy._utils._progress`."""

from __future__ import annotations

import logging

import pytest

from drevalpy._utils import _progress


def test_rss_is_the_positive_resident_set_of_this_process() -> None:
    assert 0 < _progress.rss_gb() < 1024


def test_log_stage_emits_one_lazily_formatted_record_at_the_requested_level(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_progress, "rss_gb", lambda: 2.0)
    logger = logging.getLogger("drevalpy.tests.progress")

    with caplog.at_level(logging.DEBUG, logger=logger.name):
        _progress.log_stage(logger, "plot heatmap")
        _progress.log_stage(logger, "load", level=logging.DEBUG)

    assert [r.getMessage() for r in caplog.records] == ["plot heatmap | rss=2.00 GB", "load | rss=2.00 GB"]
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.DEBUG]
