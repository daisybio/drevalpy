"""``drevalpy robustness`` command: :func:`drevalpy.robustness`, one ``fold_<k>_repeat_<r>.npz`` per repeat."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.errors import InvalidInputError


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
    from drevalpy.types import Fold

    original = Fold.load(fold)
    if "fold_index" not in original.metadata:
        raise InvalidInputError(f"{fold} records no fold_index; is it a fold written by 'drevalpy split'?")
    out = UPath(output)
    out.mkdir(parents=True, exist_ok=True)
    copies = robustness(original, n_repeats)
    for repeat, copy in enumerate(copies):
        copy.save(str(out / f"fold_{original.metadata['fold_index']}_repeat_{repeat}.npz"))
    typer.echo(f"Wrote {len(copies)} robustness folds to {out}")
