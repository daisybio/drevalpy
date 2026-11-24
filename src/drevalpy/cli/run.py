"""``drevalpy run`` command: :func:`drevalpy.run`, written as a run file."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.errors import InvalidInputError
from drevalpy.models.response_transformation import ResponseTransformation, get_response_transformation

from ._options import (
    Measure,
    NJobs,
    ResponseTransformationOption,
    TuningMetric,
    TuningOption,
    TuningSeed,
    TuningTrials,
    WandbProject,
    tuning_from_cli,
)


def run_cmd(
    model: Annotated[str, typer.Argument(help="Zoo name or recipe, such as ElasticNet or pca[gene_expression]:ridge.")],
    dataset: Annotated[str, typer.Argument(help="Registered dataset name or path to a .h5mu file.")],
    fold: Annotated[str, typer.Argument(help="Path to a fold .npz file, as written by `drevalpy split`.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output path for the run .npz file.")],
    original: Annotated[
        str | None,
        typer.Option(
            "--original",
            help="Run file of the original run of this model on the original fold. This run is then a stress test: "
            "it reuses the best hyperparameters of that run and is not tuned, so --tuning and --tuning-* are "
            "not allowed with it.",
        ),
    ] = None,
    tuning: TuningOption = None,
    tuning_metric: TuningMetric = None,
    tuning_trials: TuningTrials = None,
    seed: Annotated[int, typer.Option("--seed", help="Root seed for tuning and model fits.")] = 42,
    tuning_seed: TuningSeed = None,
    response_transformation: ResponseTransformationOption = ResponseTransformation.NONE,
    measure: Measure = None,
    wandb_project: WandbProject = None,
    n_jobs: NJobs = 1,
) -> None:
    """Train a model on one fold, predict on the test set, and save the run.

    The model is tuned unless --no-tuning is given or --original is.
    """
    from drevalpy._run import run
    from drevalpy.data._resolve import resolve_dataset
    from drevalpy.models import ModelSpec
    from drevalpy.types import Fold
    from drevalpy.types.results import RunResult

    tuning_given = tuning or any(value is not None for value in (tuning_metric, tuning_trials, tuning_seed))
    if original is not None and tuning_given:
        raise typer.BadParameter(
            "--original reuses the hyperparameters of the original run and does not tune; "
            "drop --tuning and the --tuning-* options.",
            param_hint="--original",
        )
    loaded = Fold.load(fold)
    if "split_mode" not in loaded.metadata:
        raise InvalidInputError(f"{fold} records no split_mode; is it a fold written by 'drevalpy split'?")
    ds = resolve_dataset(dataset)
    if measure is not None:
        ds = ds.with_measure(measure)
    out = UPath(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = run(
        ModelSpec.from_name(model),
        ds,
        loaded,
        tuning=None if original is not None else tuning_from_cli(tuning, tuning_metric, tuning_trials, tuning_seed),
        response_transformation=get_response_transformation(response_transformation.value),
        seed=seed,
        wandb_project=wandb_project,
        n_jobs=n_jobs,
        original=None if original is None else RunResult.load(original),
    )
    result.save(str(out))
    typer.echo(f"Result: {result.model_name} on {result.dataset_name} (fold {result.fold_index}) -> {out}")
