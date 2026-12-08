"""``drevalpy describe`` command."""

from __future__ import annotations

import sys
from typing import Annotated

import typer

from drevalpy._describe import COLUMNS, describe

from ._options import (
    DrugFeaturizerOption,
    ModelsArgument,
    PredictorOption,
    SampleFeaturizerOption,
    resolve_model_specs,
)


def describe_cmd(
    models: ModelsArgument = None,
    sample_featurizer: SampleFeaturizerOption = None,
    drug_featurizer: DrugFeaturizerOption = None,
    predictor: PredictorOption = None,
    output: Annotated[
        str | None,
        typer.Option(
            "--output",
            "-o",
            help="Write the rows as TSV to FILE ('-' for stdout) instead of printing the table.",
            metavar="FILE",
        ),
    ] = None,
) -> None:
    """Describe models: their components, accelerator, early stopping, transductive components and licenses.

    The ``--output`` TSV is meant for pipelines such as Nextflow, to route the models that use an accelerator to
    GPU nodes.
    """
    from upath import UPath

    specs = resolve_model_specs(models or [], sample_featurizer or [], drug_featurizer or [], predictor or [])
    table = describe(specs)
    if output is None:
        from drevalpy.cli.catalog._render import render_frame

        render_frame(table.rename(columns=COLUMNS), title="Models", empty_hint="No models to describe.")
    elif output == "-":
        table.to_csv(sys.stdout, sep="\t", index=False, lineterminator="\n")
    else:
        with UPath(output).open("w", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, sep="\t", index=False, lineterminator="\n")
