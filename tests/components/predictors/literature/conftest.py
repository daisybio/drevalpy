"""Process-global isolation for seeded literature predictor tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import pytorch_lightning as pl

from tests.components.predictors.literature._helpers import preserved_global_state


@pytest.fixture(autouse=True)
def _isolate_literature_training_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[None]:
    """Pin numerical fits to CPU, isolate artifacts, and restore process globals."""
    trainer_init = pl.Trainer.__init__

    def cpu_trainer_init(self, *args, **kwargs) -> None:
        kwargs["accelerator"] = "cpu"
        kwargs["devices"] = 1
        trainer_init(self, *args, **kwargs)

    monkeypatch.setattr(pl.Trainer, "__init__", cpu_trainer_init)
    monkeypatch.chdir(tmp_path)
    with preserved_global_state():
        yield
