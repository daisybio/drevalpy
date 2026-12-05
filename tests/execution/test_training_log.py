"""Tests for :mod:`drevalpy.execution._training_log`: one epoch report, named by its scope, in a process or a worker."""

from __future__ import annotations

import logging
import sys

import pytest

from drevalpy.execution._tracking import tracking_run
from drevalpy.execution._training_log import capture_worker_output, fit_scope, log_epoch, replay
from tests._fake_wandb import FakeWandb, install_fake_wandb
from tests._import_shims import block_imports


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> FakeWandb:
    return install_fake_wandb(monkeypatch)


def test_scopes_name_the_keys_and_lines_and_reentering_the_innermost_adds_nothing(
    fake_wandb: FakeWandb, caplog
) -> None:
    with caplog.at_level(logging.DEBUG, logger="drevalpy"), tracking_run("proj", name="r"):
        log_epoch(1, 2, {"val_loss": 0.5, "train_loss": 1.0})
        with fit_scope("d1"), fit_scope("d1"), fit_scope("autoencoder"):
            log_epoch(2, 2, {"train_loss": 0.25})

    assert fake_wandb.runs[0].logged == [
        {"epoch": 1.0, "train_loss": 1.0, "val_loss": 0.5},
        {"d1/autoencoder/epoch": 2.0, "d1/autoencoder/train_loss": 0.25},
    ]
    assert caplog.messages == [
        "epoch 1/2, train_loss 1.0000, val_loss 0.5000",
        "d1/autoencoder: epoch 2/2, train_loss 0.2500",
    ]


def test_a_worker_capture_keeps_rows_and_records_for_the_parent_to_replay(fake_wandb: FakeWandb, caplog) -> None:
    worker_logger = logging.getLogger("drevalpy.worker")
    handlers = list(logging.getLogger("drevalpy").handlers)
    with capture_worker_output(rows=True, level=logging.INFO) as output:
        log_epoch(1, 1, {"train_loss": 1.0})
        worker_logger.debug("below the parent's level")
        worker_logger.info("fitted %s", "d1")
        try:
            raise ValueError("no fit")
        except ValueError:
            worker_logger.exception("failed")
    with capture_worker_output(rows=False, level=logging.INFO) as without_rows:
        log_epoch(1, 1, {"train_loss": 1.0})

    assert output.rows == [{"epoch": 1.0, "train_loss": 1.0}]
    assert without_rows.rows == []
    assert logging.getLogger("drevalpy").handlers == handlers

    with caplog.at_level(logging.INFO, logger="drevalpy"), tracking_run("proj", name="r"):
        replay(output)
    assert fake_wandb.runs[0].logged == output.rows
    assert caplog.messages == ["fitted d1", "failed"]
    assert "ValueError: no fit" in caplog.text


def test_without_wandb_an_epoch_is_only_a_log_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    block_imports(monkeypatch, "wandb")

    log_epoch(1, 1, {"train_loss": 1.0})

    assert "wandb" not in sys.modules
