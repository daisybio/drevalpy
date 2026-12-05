"""``rich_markup_mode="markdown"`` renders every help text as Markdown, which drops what it takes for HTML.

A bare ``<name>`` is an HTML tag to Markdown and vanishes from the rendered help; ``*`` and ``_`` pairs turn into
emphasis and a leading ``#`` into a heading. A help text is plain prose with code in backticks, so the text a reader
sees is the source minus its backticks, and ``<name>`` has to sit inside them.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterator

import pytest
import typer.main
from rich.console import Console
from rich.markdown import Markdown
from typer.core import TyperCommand, TyperGroup
from typer.testing import CliRunner

from drevalpy.cli.main import app
from tests.cli._helpers import plain

root = typer.main.get_command(app)


def _commands(
    command: TyperCommand | TyperGroup, path: tuple[str, ...]
) -> Iterator[tuple[tuple[str, ...], TyperCommand | TyperGroup]]:
    yield path, command
    if isinstance(command, TyperGroup):
        for name, sub in command.commands.items():
            yield from _commands(sub, (*path, name))


def _helps(command: TyperCommand | TyperGroup) -> Iterator[str]:
    yield command.help or ""
    yield command.epilog or ""
    for param in command.params:
        yield getattr(param, "help", None) or ""


COMMANDS = {" ".join(path) or "drevalpy": command for path, command in _commands(root, ())}


def _squash(text: str) -> str:
    return " ".join(text.split())


def _rendered(markdown: str) -> str:
    console = Console(file=io.StringIO(), width=10_000, force_terminal=False)
    with console.capture() as capture:
        console.print(Markdown(markdown))
    return _squash(capture.get())


@pytest.mark.parametrize("name", COMMANDS)
def test_help_text_renders_as_written(name: str) -> None:
    for text in _helps(COMMANDS[name]):
        assert _rendered(text) == _squash(text.replace("`", "")), f"Markdown changes this help text: {text!r}"


@pytest.mark.parametrize("name", COMMANDS)
def test_dash_h_shows_the_help_with_every_placeholder_and_no_rst_literal(name: str) -> None:
    result = CliRunner().invoke(
        app, [*(name.split() if name != "drevalpy" else []), "-h"], env={"COLUMNS": "10000", "NO_COLOR": "1"}
    )

    assert result.exit_code == 0
    shown = _squash(plain(result.output))
    assert "Usage" in shown
    assert "``" not in shown
    for text in _helps(COMMANDS[name]):
        for placeholder in re.findall(r"<[^<>\s][^<>]*>", text):
            assert placeholder in shown, f"{placeholder} is dropped from `drevalpy {name} --help`"
