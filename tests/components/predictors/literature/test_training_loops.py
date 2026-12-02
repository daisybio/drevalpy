"""Tests for the shared epoch and early-stopping loops."""

from __future__ import annotations

import logging

import pytest

from drevalpy.components.predictors.literature._torch_training import (
    EarlyStoppingRun,
    Epoch,
    FixedEpochRun,
    run_epoch,
    train_for_epochs,
    train_with_early_stopping,
)
from drevalpy.execution._tracking import tracking_run
from tests._fake_wandb import install_fake_wandb


class _CountingModel:
    """A one-parameter torch module that records how it was driven."""

    def __init__(self) -> None:
        import torch
        from torch import nn

        self._module = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self._module.weight.fill_(0.0)
        self.saved_weights: list[float] = []
        self.reload_count = 0
        self.devices: list[object] = []

    def set_weight(self, value: float) -> None:
        import torch

        with torch.no_grad():
            self._module.weight.fill_(value)

    def weight(self) -> float:
        return float(self._module.weight.item())

    def state_dict(self):
        self.saved_weights.append(self.weight())
        return self._module.state_dict()

    def load_state_dict(self, state):
        self.reload_count += 1
        return self._module.load_state_dict(state)

    def to(self, device):
        self.devices.append(device)
        return self

    def train(self, mode: bool = True):
        return self._module.train(mode)

    def parameters(self):
        return self._module.parameters()


def _run(tmp_path, *, epochs: int, patience: int, verbose: bool = False) -> EarlyStoppingRun:
    return EarlyStoppingRun(
        epochs=epochs,
        patience=patience,
        checkpoint_dir=tmp_path,
        model_name="Scripted",
        verbose=verbose,
    )


def _drive(model, run: EarlyStoppingRun, val_losses: list[float]) -> list[int]:
    import torch

    reached: list[int] = []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    def train_loss(batch) -> torch.Tensor:
        epoch = len(reached)
        reached.append(epoch)
        model.set_weight(float(epoch))
        return (next(model.parameters()) * 0).sum() + 1.0

    def val_loss(batch) -> torch.Tensor:
        return torch.tensor(val_losses[len(reached) - 1])

    train_with_early_stopping(
        model, run, Epoch([None], train_loss), Epoch([None], val_loss), optimizer, torch.device("cpu")
    )
    return reached


@pytest.mark.parametrize(
    ("epochs", "patience", "losses", "reached", "saved"),
    [
        (4, 2, [4.0, 3.0, 2.0, 1.0], [0, 1, 2, 3], [0.0, 1.0, 2.0, 3.0]),
        (10, 2, [1.0, 2.0, 3.0, 4.0], [0, 1, 2], [0.0]),
        (10, 2, [5.0, 6.0, 4.0, 7.0, 8.0], [0, 1, 2, 3, 4], [0.0, 2.0]),
    ],
    ids=["improving", "patience-stops", "improvement-resets-patience"],
)
def test_patience_counts_consecutive_non_improving_epochs(tmp_path, epochs, patience, losses, reached, saved) -> None:
    model = _CountingModel()

    assert _drive(model, _run(tmp_path, epochs=epochs, patience=patience), losses) == reached
    assert model.saved_weights == saved


def test_the_best_epochs_weights_are_reloaded_and_the_model_moved_to_the_device(tmp_path) -> None:
    import torch

    model = _CountingModel()

    _drive(model, _run(tmp_path, epochs=4, patience=4), [5.0, 6.0, 4.0, 7.0])

    assert model.reload_count == 1
    assert model.weight() == pytest.approx(2.0)
    assert model.devices == [torch.device("cpu")]


def test_checkpoints_are_written_per_model_and_runs_do_not_collide(tmp_path) -> None:
    directory = tmp_path / "nested" / "checkpoints"

    for _ in range(2):
        _drive(_CountingModel(), _run(directory, epochs=1, patience=1), [1.0])

    written = list(directory.glob("*.pth"))
    assert len(written) == 2
    assert all(p.name.startswith("version-") and p.name.endswith("_best_Scripted_model.pth") for p in written)


def test_progress_is_silent_unless_the_run_is_verbose(tmp_path, caplog) -> None:
    with caplog.at_level(logging.INFO):
        _drive(_CountingModel(), _run(tmp_path, epochs=1, patience=1), [1.0])
    assert caplog.messages == []

    with caplog.at_level(logging.INFO):
        _drive(_CountingModel(), _run(tmp_path, epochs=10, patience=1, verbose=True), [1.0, 2.0])
    output = "\n".join(caplog.messages)
    assert "Scripted: Epoch [1/10] Training Loss:" in output
    assert "Scripted: Epoch [1/10] Validation Loss:" in output
    assert "Scripted: Reloading the best model" in output
    assert "Scripted: Early stopping triggered at epoch 2" in caplog.messages


def test_each_epoch_is_logged_to_the_active_tracking_run_only(tmp_path, monkeypatch) -> None:
    fake = install_fake_wandb(monkeypatch)
    _drive(_CountingModel(), _run(tmp_path, epochs=2, patience=2), [2.0, 1.0])
    assert fake.runs == []

    with tracking_run("proj", name="r"):
        _drive(_CountingModel(), _run(tmp_path, epochs=2, patience=2), [2.0, 1.0])

    assert fake.runs[0].logged == [
        {"epoch": 1, "train_loss": 1.0, "val_loss": 2.0},
        {"epoch": 2, "train_loss": 1.0, "val_loss": 1.0},
    ]


def _linear_model_and_loader():
    import torch
    from torch import nn

    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)
    loader = [(torch.tensor([[1.0]]), torch.tensor([[2.0]])), (torch.tensor([[2.0]]), torch.tensor([[4.0]]))]
    return model, loader


def _squared_error(model):
    def batch_loss(batch):
        inputs, targets = batch
        return ((model(inputs) - targets) ** 2).mean()

    return batch_loss


def test_run_epoch_in_train_mode_updates_the_parameters_and_returns_the_mean_loss() -> None:
    import torch

    model, loader = _linear_model_and_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.eval()

    mean_loss = run_epoch(model, loader, _squared_error(model), optimizer)

    assert model.training
    assert mean_loss == pytest.approx((4.0 + (0.8 - 4.0) ** 2) / 2)
    assert model.weight.item() != 0.0


def test_run_epoch_in_eval_mode_leaves_parameters_and_gradients_untouched() -> None:
    model, loader = _linear_model_and_loader()
    model.train()
    grad_modes: list[bool] = []

    def batch_loss(batch):
        import torch

        grad_modes.append(torch.is_grad_enabled())
        return _squared_error(model)(batch)

    mean_loss = run_epoch(model, loader, batch_loss, None)

    assert not model.training
    assert mean_loss == pytest.approx((4.0 + 16.0) / 2)
    assert model.weight.item() == 0.0
    assert model.weight.grad is None
    assert grad_modes == [False, False]


def test_run_epoch_over_an_empty_loader_returns_zero() -> None:
    model, _ = _linear_model_and_loader()

    assert run_epoch(model, [], _squared_error(model), None) == 0.0


def test_train_for_epochs_runs_the_whole_budget_keeps_the_last_weights_and_logs_each_epoch(monkeypatch, caplog) -> None:
    import torch

    fake = install_fake_wandb(monkeypatch)
    model, loader = _linear_model_and_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run = FixedEpochRun(epochs=3, model_name="Fixed", verbose=True)

    with caplog.at_level(logging.INFO), tracking_run("proj", name="r"):
        train_for_epochs(model, run, Epoch(loader, _squared_error(model)), optimizer)

    assert [entry["epoch"] for entry in fake.runs[0].logged] == [1, 2, 3]
    assert fake.runs[0].logged[0]["train_loss"] > fake.runs[0].logged[-1]["train_loss"]
    assert "Fixed: Epoch [3/3] Training Loss:" in "\n".join(caplog.messages)
    assert model.weight.item() == pytest.approx(2.0, abs=1.0)


def test_train_for_epochs_is_silent_unless_verbose(caplog) -> None:
    import torch

    model, loader = _linear_model_and_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with caplog.at_level(logging.INFO):
        train_for_epochs(
            model, FixedEpochRun(epochs=1, model_name="Fixed"), Epoch(loader, _squared_error(model)), optimizer
        )

    assert caplog.messages == []


def test_run_epoch_clips_the_gradient_norm_before_each_step() -> None:
    import torch

    model, loader = _linear_model_and_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

    run_epoch(model, loader[:1], _squared_error(model), optimizer, max_grad_norm=0.5)

    # The gradient of (w * 1 - 2) ** 2 at w = 0 is -4; clipped to norm 0.5, one step of lr 1 moves w by 0.5.
    assert model.weight.item() == pytest.approx(0.5)
