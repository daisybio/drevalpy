"""``drevalpy report`` command: :func:`drevalpy.report`, written as a MultiQC report."""

from __future__ import annotations

from typing import Annotated

import typer


def report_cmd(
    experiment: Annotated[str, typer.Argument(help="Path to a saved ExperimentResult directory.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output directory for the report.")] = "report",
    title: Annotated[str, typer.Option("--title", "-t", help="Report title.")] = "Drug Response Evaluation",
    reference_model: Annotated[
        str | None, typer.Option("--reference-model", "-r", help="Normalize metrics against this model.")
    ] = None,
) -> None:
    """Generate a MultiQC report from an ExperimentResult."""
    from drevalpy import report

    report(experiment, output, title=title, reference_model=reference_model)
    typer.echo(f"Report generated at {output}")
