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
        typer.Option("--randomization-type", "-t", case_sensitive=False, help="How to replace the view."),
    ] = RandomizationType.PERMUTATION,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
) -> None:
    """Generate randomized datasets for feature importance testing.

    Produces copies of the dataset with views shuffled according to the randomization modes, based on the
    model's views.
    """
    from rich.progress import Progress

    from drevalpy.data import load
    from drevalpy.execution._randomization import randomization
    from drevalpy.models import ModelSpec

    randomized = randomization(
        ModelSpec.from_name(model), load(dataset), modes, randomization_type=randomization_type, seed=seed
    )
    out = UPath(output)
    out.mkdir(parents=True, exist_ok=True)
    with Progress() as progress:
        task = progress.add_task("Writing randomized datasets", total=len(randomized))
        for rds in randomized:
            mode_tag, view_tag = rds.randomization or ("unknown", "0")
            rds.save(str(out / f"{mode_tag}__{view_tag}.h5mu"))
            progress.advance(task)
    typer.echo(f"Wrote {len(randomized)} randomized datasets to {out}")
