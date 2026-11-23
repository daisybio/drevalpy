"""``drevalpy load`` command: :func:`drevalpy.load`, written as an ``.h5mu`` file."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath


def load_cmd(
    name: Annotated[str, typer.Argument(help="Registered dataset name or path to a .h5mu file.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5mu file path.")],
) -> None:
    """Load a dataset and write it to an output file.

    Resolves the dataset by name (downloading if needed) and writes it as .h5mu.
    """
    from drevalpy.data import load

    path = UPath(output)
    dataset = load(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save(path)
    typer.echo(f"Wrote {dataset.name} to {path}")
