"""``drevalpy describe`` command."""

from __future__ import annotations

import csv
import sys
from contextlib import redirect_stdout
from typing import Annotated, TextIO

import typer

from drevalpy._describe import COLUMNS, describe

from ._options import (
    DrugFeaturizerOption,
    ModelsArgument,
    PredictorOption,
    SampleFeaturizerOption,
    resolve_model_specs,
)


def _write_tsv(rows: list[dict[str, str]], stream: TextIO) -> None:
    """Write *rows* as TSV with a header row of the column keys.

    :param rows: Rows as returned by :func:`drevalpy.describe`.
    :param stream: Text stream to write to.
    """
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows([row[key] for key in COLUMNS] for row in rows)


def _render_table(rows: list[dict[str, str]]) -> None:
    """Print *rows* as a rich table on stdout.

    :param rows: Rows as returned by :func:`drevalpy.describe`.
    """
    from drevalpy.cli.catalog._render import EMPTY_CELL, render_rows

    render_rows(
        [[row[key] or EMPTY_CELL for key in COLUMNS] for row in rows],
        columns=list(COLUMNS.values()),
        title="Models",
        empty_hint="No models to describe.",
    )


def describe_cmd(
    models: ModelsArgument = None,
    sample_featurizer: SampleFeaturizerOption = None,
    drug_featurizer: DrugFeaturizerOption = None,
    predictor: PredictorOption = None,
    output: Annotated[
        str | None,
        typer.Option("--output", "-o", help="Also write the rows as TSV to FILE ('-' for stdout).", metavar="FILE"),
    ] = None,
) -> None:
    """Describe models: their components, whether they use an accelerator, early stopping and licenses.

    The ``--output`` TSV is meant for pipelines such as Nextflow, to route the models that use an accelerator to
    GPU nodes.
    """
    from upath import UPath

    specs = resolve_model_specs(models or [], sample_featurizer or [], drug_featurizer or [], predictor or [])
    rows = describe(specs)
    if output == "-":
        # Keep stdout clean TSV; rich's console writes to whatever sys.stdout is at print time.
        with redirect_stdout(sys.stderr):
            _render_table(rows)
        _write_tsv(rows, sys.stdout)
        return
    _render_table(rows)
    if output is not None:
        with UPath(output).open("w", encoding="utf-8", newline="") as stream:
            _write_tsv(rows, stream)
        typer.echo(f"Wrote {len(rows)} model(s) to {output}")
