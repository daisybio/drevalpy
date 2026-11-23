"""The command line and the Python API offer the same tasks under the same names, with the same arguments.

``drevalpy.<name>(...)`` is ``drevalpy <name>`` (a ``_`` of the function is a ``-`` of the command), and a command
group is a Python subpackage: ``drevalpy curation plan`` is ``drevalpy.curation.plan``. The command reads its file
arguments, calls the function, and writes what it returns to ``--output/-o``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import pytest
import typer.main
from typer.core import TyperArgument, TyperCommand, TyperGroup, TyperOption

import drevalpy
import drevalpy.curation
from drevalpy.cli.main import app

#: Command groups; each is a Python subpackage (``curation``) or the CLI view of one (``list`` of ``registry``).
GROUPS = {"curation", "list"}

#: Required positional parameters of a function that its command takes as a repeatable option, because a list
#: parameter is variadic only as the last positional argument.
OPTION_PARAMETERS = {"experiment": {"models"}}

#: A parameter that names the directory a function writes to is the command's ``--output``.
OUTPUT_PARAMETERS = {"output_dir"}

root = typer.main.get_command(app)
assert isinstance(root, TyperGroup)


def _functions() -> dict[str, Callable[..., object]]:
    """Return the functions ``drevalpy`` defines, by their command name; classes and ``registry`` are no tasks."""
    return {
        name.replace("_", "-"): value
        for name, value in vars(drevalpy).items()
        if not name.startswith("_") and inspect.isfunction(value) and value.__module__.startswith("drevalpy.")
    }


def _commands(group: TyperGroup) -> dict[str, TyperCommand]:
    return {name: command for name, command in group.commands.items() if not isinstance(command, TyperGroup)}


def _arguments(command: TyperCommand) -> list[str]:
    return [param.name for param in command.params if isinstance(param, TyperArgument) and param.name]


def _required_positionals(function: Callable[..., object], skip: set[str]) -> list[str]:
    return [
        name
        for name, param in inspect.signature(function).parameters.items()
        if param.kind is param.POSITIONAL_OR_KEYWORD and param.default is param.empty and name not in skip
    ]


def test_the_groups_are_the_curation_and_list_groups() -> None:
    assert {name for name, command in root.commands.items() if isinstance(command, TyperGroup)} == GROUPS


def test_every_command_has_a_function_and_every_function_a_command() -> None:
    assert set(_commands(root)) == set(_functions())


def test_every_curation_command_has_a_function_of_the_same_name() -> None:
    curation = root.commands["curation"]
    assert isinstance(curation, TyperGroup)
    for name in curation.commands:
        assert inspect.isfunction(getattr(drevalpy.curation, name.replace("-", "_"))), name


@pytest.mark.parametrize("name", sorted(_functions()))
def test_the_positional_arguments_are_the_required_positional_parameters(name: str) -> None:
    skip = OUTPUT_PARAMETERS | OPTION_PARAMETERS.get(name, set())

    assert _arguments(_commands(root)[name]) == _required_positionals(_functions()[name], skip)


def _output_options(command: TyperCommand) -> list[TyperOption]:
    return [
        param
        for param in command.params
        if isinstance(param, TyperOption) and "--output" in param.opts and "-o" in param.opts
    ]


@pytest.mark.parametrize("name", sorted(_functions()))
def test_every_command_writes_to_output(name: str) -> None:
    assert len(_output_options(_commands(root)[name])) == 1


def test_every_curation_command_writes_to_output() -> None:
    curation = root.commands["curation"]
    assert isinstance(curation, TyperGroup)
    for command in curation.commands.values():
        assert len(_output_options(command)) == 1, command.name
