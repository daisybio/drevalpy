"""Tests for ``drevalpy load``."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from typer.testing import CliRunner
from upath import UPath

from drevalpy.cli.main import app
from drevalpy.errors import UnknownNameError
from tests.cli._helpers import FakeDataset, patch_loader, plain

runner = CliRunner()


@pytest.fixture()
def dataset() -> FakeDataset:
    return FakeDataset(name="TOYv1")


@pytest.fixture()
def loader(monkeypatch: pytest.MonkeyPatch, dataset: FakeDataset) -> Mock:
    return patch_loader(monkeypatch, Mock(return_value=dataset))


def test_loads_by_name_and_writes_to_the_requested_path(loader: Mock, dataset: FakeDataset, tmp_path: UPath) -> None:
    out = tmp_path / "nested" / "deeper" / "out.h5mu"

    result = runner.invoke(app, ["load", "TOYv1", "-o", str(out)])

    assert result.exit_code == 0, result.output
    assert loader.call_args.args == ("TOYv1",)
    assert out.parent.is_dir()
    assert out.read_text(encoding="utf-8") == "stub-h5mu"
    assert f"Wrote TOYv1 to {out}" in plain(result.output)


def test_a_path_is_forwarded_unchanged(loader: Mock, tmp_path: UPath) -> None:
    source = tmp_path / "local.h5mu"

    runner.invoke(app, ["load", str(source), "-o", str(tmp_path / "out.h5mu")])

    assert loader.call_args.args == (str(source),)


def test_a_loader_error_is_reported_without_a_traceback_and_writes_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: UPath
) -> None:
    def boom(name: str) -> FakeDataset:
        raise UnknownNameError(f"Unknown dataset {name!r}")

    patch_loader(monkeypatch, boom)
    out = tmp_path / "out.h5mu"

    result = runner.invoke(app, ["load", "NoSuchDataset", "-o", str(out)])

    assert result.exit_code == 1
    assert plain(result.output).strip() == "Error: Unknown dataset 'NoSuchDataset'"
    assert not out.exists()
