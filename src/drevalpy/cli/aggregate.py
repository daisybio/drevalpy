"""``drevalpy aggregate`` command: :func:`drevalpy.aggregate`, written as an experiment directory."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from ._options import GroupByOption
from ._summary import format_grouped_summary, resolve_group_by_dataset


def aggregate_cmd(
    runs: Annotated[list[str], typer.Argument(help="Paths to RunResult .npz files.")],
    output: Annotated[
        str, typer.Option("--output", "-o", help="Output directory for the ExperimentResult.")
    ] = "experiment_results",
    group_by: GroupByOption = None,
    dataset: Annotated[
        list[str] | None,
        typer.Option(
            "--dataset",
            "-d",
            help="Dataset name or .h5mu path the runs were made on; repeat for several studies. "
            "Read only for a --group-by that is a dataset annotation.",
        ),
    ] = None,
) -> None:
    """Aggregate parallel RunResult files into an ExperimentResult."""
    from drevalpy import aggregate

    group_dataset = resolve_group_by_dataset(group_by, dataset)
    experiment = aggregate(runs)
    out = UPath(output)
    out.mkdir(parents=True, exist_ok=True)
    experiment.save(str(out))
    typer.echo(f"Aggregated {len(runs)} runs into ExperimentResult at {out}")
    typer.echo(repr(experiment))
    if group_by is not None:
        typer.echo(format_grouped_summary(experiment, group_by, group_dataset))
