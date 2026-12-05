"""Tests for the shared Lightning fit wrapper."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import pytorch_lightning as pl
from upath import UPath

from drevalpy.components.predictors._lightning_epoch_report import EpochReport
from drevalpy.components.predictors._lightning_training import LightningRun, run_lightning_fit
from drevalpy.execution._tracking import tracking_run
from tests._fake_wandb import install_fake_wandb
from tests.components.predictors._helpers import spy_trainer

N_PAIRS = 4
FEATURE_DIM = 2


@pytest.fixture(autouse=True)
def _trainer_logs_in_tmp_path(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)


def _loaders(*, with_validation: bool):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    rng = np.random.default_rng(0)
    features = torch.as_tensor(rng.normal(size=(N_PAIRS, FEATURE_DIM)), dtype=torch.float32)
    response = torch.linspace(0.0, 1.0, N_PAIRS, dtype=torch.float32).unsqueeze(-1)
    dataset = TensorDataset(features, response)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=2, shuffle=False) if with_validation else None
    return train_loader, val_loader


class _TinyModule(pl.LightningModule):
    def __init__(self) -> None:
        import torch
        from torch import nn

        super().__init__()
        self.layer = nn.Linear(FEATURE_DIM, 1)
        self.loss = nn.MSELoss()
        self.validated = False
        self._torch = torch

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        features, response = batch
        loss = self.loss(self.layer(features), response)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        features, response = batch
        loss = self.loss(self.layer(features), response)
        self.log("val_loss", loss, on_step=False, on_epoch=True)
        self.validated = True
        return loss

    def configure_optimizers(self):
        return self._torch.optim.SGD(self.parameters(), lr=0.01)


def _run(tmp_path, **overrides) -> LightningRun:
    settings: dict[str, object] = {"max_epochs": 1, "patience": 1, "checkpoint_dir": tmp_path}
    settings.update(overrides)
    return LightningRun(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(("with_validation", "monitor"), [(False, "train_loss"), (True, "val_loss")])
def test_the_monitored_metric_follows_whether_a_validation_loader_is_supplied(
    tmp_path, with_validation: bool, monitor: str
) -> None:
    module = _TinyModule()
    train_loader, val_loader = _loaders(with_validation=with_validation)

    checkpoint = run_lightning_fit(module, train_loader, val_loader, _run(tmp_path))

    assert isinstance(checkpoint, pl.callbacks.ModelCheckpoint)
    assert checkpoint.monitor == monitor
    assert module.validated is with_validation


def test_checkpoints_land_in_distinct_randomised_subdirectories_and_only_the_best_is_kept(tmp_path) -> None:
    import torch

    train_loader, val_loader = _loaders(with_validation=False)
    dirs = set()
    for _ in range(2):
        checkpoint = run_lightning_fit(_TinyModule(), train_loader, val_loader, _run(tmp_path / "runs", max_epochs=3))
        dirs.add(str(checkpoint.dirpath))

    assert len(dirs) == 2
    assert checkpoint.best_model_path.endswith(".ckpt")
    assert str(checkpoint.dirpath).startswith(str(tmp_path / "runs"))
    assert "version-" in str(checkpoint.dirpath)
    assert checkpoint.save_top_k == 1
    assert len(list(UPath(checkpoint.dirpath).glob("*.ckpt"))) == 1
    assert "optimizer_states" in torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)


def test_save_weights_only_produces_a_checkpoint_without_optimizer_state(tmp_path) -> None:
    import torch

    train_loader, val_loader = _loaders(with_validation=False)

    checkpoint = run_lightning_fit(_TinyModule(), train_loader, val_loader, _run(tmp_path, save_weights_only=True))

    payload = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
    assert "state_dict" in payload
    assert "optimizer_states" not in payload


@pytest.mark.slow
def test_trainer_settings_follow_the_run(tmp_path, monkeypatch) -> None:
    seen = spy_trainer(monkeypatch)
    train_loader, val_loader = _loaders(with_validation=True)
    run = _run(tmp_path, devices=1, patience=7)

    run_lightning_fit(_TinyModule(), train_loader, val_loader, run)

    (first,) = seen
    assert (first["accelerator"], first["devices"]) == ("cpu", 1)
    assert (first["logger"], first["enable_progress_bar"], first["enable_model_summary"]) == (False, False, False)
    (stopping,) = [c for c in list(first["callbacks"]) if isinstance(c, pl.callbacks.EarlyStopping)]  # type: ignore[attr-defined,arg-type]
    assert (stopping.patience, stopping.monitor) == (7, "val_loss")


def test_without_checkpointing_no_callback_is_attached_and_none_is_returned(tmp_path, monkeypatch) -> None:
    seen = spy_trainer(monkeypatch)
    train_loader, val_loader = _loaders(with_validation=True)

    checkpoint = run_lightning_fit(_TinyModule(), train_loader, val_loader, _run(tmp_path, checkpoint=False))

    assert checkpoint is None
    assert [type(callback) for callback in list(seen[0]["callbacks"])] == [EpochReport]  # type: ignore[arg-type]
    assert not list(UPath(tmp_path).rglob("*.ckpt"))


def test_a_fit_reports_every_epoch_to_the_tracking_run(tmp_path, monkeypatch) -> None:
    fake = install_fake_wandb(monkeypatch)
    train_loader, val_loader = _loaders(with_validation=True)

    with tracking_run("proj", name="r"):
        run_lightning_fit(_TinyModule(), train_loader, val_loader, _run(tmp_path, max_epochs=2, checkpoint=False))

    assert [row["epoch"] for row in fake.runs[0].logged] == [1.0, 2.0]
    assert all(set(row) == {"epoch", "train_loss", "val_loss"} for row in fake.runs[0].logged)


def test_lightning_info_lines_are_held_back_and_its_levels_restored(tmp_path, capfd) -> None:
    train_loader, val_loader = _loaders(with_validation=False)
    levels = [logging.getLogger(name).level for name in ("pytorch_lightning", "lightning_fabric")]

    run_lightning_fit(_TinyModule(), train_loader, val_loader, _run(tmp_path, max_epochs=1, checkpoint=False))

    assert "GPU available" not in capfd.readouterr().err
    assert [logging.getLogger(name).level for name in ("pytorch_lightning", "lightning_fabric")] == levels
