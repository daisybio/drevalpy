"""The command line and the Python API offer the same tasks under the same names, with the same arguments.

``drevalpy.<name>(...)`` is ``drevalpy <name>`` (a ``_`` of the function is a ``-`` of the command), and a command
group is a Python subpackage: ``drevalpy curation plan`` is ``drevalpy.curation.plan``. The command reads its file
arguments, calls the function with the same parameters, and writes what it returns to ``--output/-o``. Where a
command differs from its function, the maps below say how: each option only the command has is the command-line
spelling of one Python parameter, and each parameter only the function has has a reason.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator

import pytest
import typer.main
from typer.core import TyperArgument, TyperCommand, TyperGroup, TyperOption

import drevalpy
import drevalpy.curation
from drevalpy.cli.main import app

#: Command groups; each is a Python subpackage (``curation``) or the CLI view of one (``list`` of ``registry``).
GROUPS = {"curation", "list"}

#: The one function that writes a directory itself, with the parameter that names it: ``experiment`` saves each run
#: into its resume store as the run finishes, so the command's ``--output`` is that parameter. Every other function
#: returns what the command writes.
OUTPUT_PARAMETERS = {"experiment": "output_dir"}

#: Options only a command has, each the command-line spelling of one parameter of its function, or ``None`` when it
#: only changes what the command prints (``--group-by``) or reads for that (aggregate's ``--dataset``).
CLI_SPELLINGS: dict[str, str | None] = {
    "no_quality_filter": "quality",
    "min_relevance_score": "quality",
    "min_abs_fold_change": "quality",
    "tuning_metric": "tuning",
    "tuning_trials": "tuning",
    "tuning_seed": "tuning",
    "sample_featurizer": "models",
    "drug_featurizer": "models",
    "predictor": "models",
    "measure": "dataset",
    "group_by": None,
    "dataset": None,
}

#: Parameters only a function has, by command: why the command does not take them.
PYTHON_ONLY: dict[str, dict[str, str]] = {
    "aggregate": {"failures": "a workflow manager reports a failed job, so the command has no failures to record"},
    "synthetic": {
        name: "the command makes the default simulated dataset; the generator options are for Python"
        for name in (
            "omics",
            "sample_views",
            "drug_views",
            "uns_payloads",
            "extra_layers",
            "feature_names",
            "n_features",
            "missing_fraction",
            "low_quality_fraction",
        )
    },
}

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


def _curation() -> TyperGroup:
    curation = root.commands["curation"]
    assert isinstance(curation, TyperGroup)
    return curation


def _pairs() -> Iterator[tuple[str, Callable[..., object], TyperCommand]]:
    """Yield ``(display name, function, command)`` for every command that has a function."""
    commands = _commands(root)
    for name, function in _functions().items():
        yield name, function, commands[name]
    for name, command in _commands(_curation()).items():
        yield f"curation {name}", getattr(drevalpy.curation, name.replace("-", "_")), command


PAIRS = {name: (function, command) for name, function, command in _pairs()}


def _arguments(command: TyperCommand) -> list[str]:
    return [param.name for param in command.params if isinstance(param, TyperArgument) and param.name]


def _options(command: TyperCommand) -> set[str]:
    return {param.name for param in command.params if isinstance(param, TyperOption) and param.name}


def _required_positionals(function: Callable[..., object]) -> list[str]:
    return [
        name
        for name, param in inspect.signature(function).parameters.items()
        if param.kind is param.POSITIONAL_OR_KEYWORD and param.default is param.empty
    ]


def _only_the_command_has(name: str) -> set[str]:
    """Return the parameters of the command of *name* that its function lacks, not counting ``output``."""
    function, command = PAIRS[name]
    params = {param.name for param in command.params if param.name and param.name != "help"}
    return params - set(inspect.signature(function).parameters) - {"output"}


def _only_the_function_has(name: str) -> set[str]:
    """Return the parameters of the function of *name* that neither the command nor a spelling of one has."""
    function, command = PAIRS[name]
    params = {param.name for param in command.params if param.name}
    spelled = {CLI_SPELLINGS[option] for option in _only_the_command_has(name)}
    return set(inspect.signature(function).parameters) - params - spelled - {OUTPUT_PARAMETERS.get(name)}


def test_the_groups_are_the_curation_and_list_groups() -> None:
    assert {name for name, command in root.commands.items() if isinstance(command, TyperGroup)} == GROUPS


def test_every_command_has_a_function_and_every_function_a_command() -> None:
    assert set(_commands(root)) == set(_functions())


def test_every_curation_command_has_a_function_of_the_same_name() -> None:
    for name in _curation().commands:
        assert inspect.isfunction(getattr(drevalpy.curation, name.replace("-", "_"))), name


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_the_positional_arguments_are_the_required_positional_parameters(name: str) -> None:
    function, command = PAIRS[name]

    assert _arguments(command) == _required_positionals(function)


def _output_options(command: TyperCommand) -> list[TyperOption]:
    return [
        param
        for param in command.params
        if isinstance(param, TyperOption) and "--output" in param.opts and "-o" in param.opts
    ]


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_every_command_writes_to_output(name: str) -> None:
    assert len(_output_options(PAIRS[name][1])) == 1


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_every_option_only_the_command_has_is_the_spelling_of_one_parameter(name: str) -> None:
    function, _ = PAIRS[name]
    parameters = set(inspect.signature(function).parameters)

    for option in _only_the_command_has(name):
        assert option in CLI_SPELLINGS, f"{name}: --{option.replace('_', '-')} has no entry in CLI_SPELLINGS"
        target = CLI_SPELLINGS[option]
        assert target is None or target in parameters, f"{name}: --{option} spells {target}, which is no parameter"


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_every_parameter_only_the_function_has_has_a_reason(name: str) -> None:
    assert _only_the_function_has(name) == set(PYTHON_ONLY.get(name, {}))


def test_the_experiment_output_is_the_parameter_that_names_its_directory() -> None:
    function, command = PAIRS["experiment"]

    assert OUTPUT_PARAMETERS == {"experiment": "output_dir"}
    assert "output_dir" in inspect.signature(function).parameters
    assert len(_output_options(command)) == 1


def test_the_maps_hold_nothing_that_no_command_needs() -> None:
    needed = {option for name in PAIRS for option in _only_the_command_has(name)}
    reasons = {name for name in PYTHON_ONLY if _only_the_function_has(name)}

    assert set(CLI_SPELLINGS) == needed
    assert set(PYTHON_ONLY) == reasons
    assert all(name in PAIRS for name in PYTHON_ONLY)
