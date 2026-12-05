"""``drevalpy split`` command: :func:`drevalpy.split`, one ``fold_<i>.npz`` per fold."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.data.splitters._split import DEFAULT_N_SPLITS, DEFAULT_SEED, DEFAULT_VALIDATION_RATIO

from ._options import (
    Measure,
    MinAbsFoldChange,
    MinRelevanceScore,
    NoQualityFilter,
    NSplits,
    ValidationRatio,
    dataset_from_cli,
    quality_from_cli,
)


def split_cmd(
    dataset: Annotated[str, typer.Argument(help="Registered dataset name or path to a .h5mu file.")],
    mode: Annotated[str, typer.Argument(help="Split mode: LPO, LSO, LDO, LTO or LStO.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output directory for the fold .npz files.")],
    n_splits: NSplits = DEFAULT_N_SPLITS,
    validation_ratio: ValidationRatio = DEFAULT_VALIDATION_RATIO,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = DEFAULT_SEED,
    measure: Measure = None,
    no_quality_filter: NoQualityFilter = False,
    min_relevance_score: MinRelevanceScore = None,
    min_abs_fold_change: MinAbsFoldChange = None,
) -> None:
    """Split a dataset into cross-validation folds.

    Writes one ``fold_<i>.npz`` file per fold to the output directory. Pairs whose fitted curve fails the
    curve-quality rule are left out of every fold, and so are pairs without the response measure;
    the rule and the measure are recorded in the fold metadata.
    """
    from rich.progress import Progress

    from drevalpy.data import split

    folds = split(
        dataset_from_cli(dataset, measure),
        mode,
        n_splits=n_splits,
        validation_ratio=validation_ratio,
        seed=seed,
        quality=quality_from_cli(no_quality_filter, min_relevance_score, min_abs_fold_change),
    )
    out = UPath(output)
    with Progress() as progress:
        task = progress.add_task("Writing folds", total=len(folds))
        for fold in folds:
            fold.save(out / fold.filename)
            progress.advance(task)
    typer.echo(f"Wrote {len(folds)} folds to {out}")
