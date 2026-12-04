"""Tests for ``TrainingContext``."""

from __future__ import annotations

import tempfile
from pathlib import Path

from drevalpy.types.data.training_context import TrainingContext


def test_default_checkpoint_dir_is_a_unique_temp_path_not_the_cwd() -> None:
    first, second = TrainingContext(), TrainingContext()

    assert first.checkpoint_dir != second.checkpoint_dir
    assert first.checkpoint_dir.is_absolute()
    assert Path(tempfile.gettempdir()) in Path(str(first.checkpoint_dir)).parents
    assert not first.checkpoint_dir.exists()
