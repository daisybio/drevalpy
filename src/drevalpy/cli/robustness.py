"""``drevalpy robustness`` command: :func:`drevalpy.robustness`, one ``fold_<k>_repeat_<r>.npz`` per repeat."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from ._options import fold_from_cli


def robustness_cmd(
    fold: Annotated[str, typer.Argument(help="Path to a fold .npz file, as written by `drevalpy split`.")],
    n_repeats: Annotated[int, typer.Argument(min=1, help="Number of shuffled copies of the fold.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output directory for the fold copies.")],
) -> None:
    """Write shuffled copies of one fold for robustness testing.

    A copy has the masks of the fold with its pairs in another random order, and is written as
    ``fold_<k>_repeat_<r>.npz`` for the fold index ``k`` of the fold. Run a model on a copy with
    ``drevalpy run``.
    """
    from drevalpy.execution._robustness import robustness

    original = fold_from_cli(fold)
    out = UPath(output)
    copies = robustness(original, n_repeats)
    for repeat, copy in enumerate(copies):
        copy.save(out / f"fold_{original.fold_index}_repeat_{repeat}.npz")
    typer.echo(f"Wrote {len(copies)} robustness folds to {out}")
