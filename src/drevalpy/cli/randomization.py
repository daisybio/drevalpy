"""``drevalpy randomization`` command: :func:`drevalpy.randomization`, one ``<mode>__<view>.h5mu`` per test."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.types.enums import RandomizationMode, RandomizationType


def randomization_cmd(
    model: Annotated[str, typer.Argument(help="Zoo name or recipe, such as ElasticNet or pca[gene_expression]:ridge.")],
    dataset: Annotated[str, typer.Argument(help="Registered dataset name or path to a .h5mu file.")],
    modes: Annotated[
        list[RandomizationMode],
        typer.Argument(case_sensitive=False, help="Randomization mode(s): SVRC, SVCC, SVRD, SVCD."),
    ],
    output: Annotated[str, typer.Option("--output", "-o", help="Output directory for the randomized .h5mu files.")],
    randomization_type: Annotated[
        RandomizationType,
        typer.Option("--randomization-type", "-t", case_sensitive=False, help="How to randomize the view."),
    ] = RandomizationType.PERMUTATION,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
) -> None:
    """Generate randomized datasets for feature importance testing.

    Writes one copy of the dataset per test of the randomization modes, from the model's views. A copy holds
    the original data and the views a model trained on it shuffles.
    """
    from rich.progress import Progress

    from drevalpy.execution._randomization import randomization

    randomized = randomization(model, dataset, modes, randomization_type=randomization_type, seed=seed)
    out = UPath(output)
    with Progress() as progress:
        task = progress.add_task("Writing randomized datasets", total=len(randomized))
        for rds in randomized:
            mode, view = rds.randomization.key
            rds.save(out / f"{mode}__{view}.h5mu")
            progress.advance(task)
    typer.echo(f"Wrote {len(randomized)} randomized datasets to {out}")
