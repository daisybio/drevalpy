"""``drevalpy final-model`` command."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.models.response_transformation import ResponseTransformation, get_response_transformation

from ._options import (
    Measure,
    MinAbsFoldChange,
    MinRelevanceScore,
    NJobs,
    NoQualityFilter,
    ResponseTransformationOption,
    TuningMetric,
    TuningOption,
    TuningSeed,
    TuningTrials,
    dataset_from_cli,
    quality_from_cli,
    tuning_from_cli,
)


def _check_split_mode(mode: str) -> str:
    """Typer callback: accept a registered split mode.

    :param mode: The value of ``--split-mode``.
    :returns: *mode*, unchanged.
    :raises typer.BadParameter: If *mode* is not a registered splitter, naming the valid ones.
    """
    from drevalpy.registry.splitter import splitter_registry

    if mode not in splitter_registry:
        raise typer.BadParameter(f"{mode!r} is not a split mode; choose one of {', '.join(splitter_registry.names())}.")
    return mode


#: File of the model directory that holds the saved model.
MODEL_FILE = "model.zip"


def final_model_cmd(
    model: Annotated[str, typer.Argument(help="Zoo name or recipe, such as ElasticNet or pca[gene_expression]:ridge.")],
    dataset: Annotated[str, typer.Argument(help="Dataset name or .h5mu path; every observed pair is used.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Model directory to create; it receives model.zip.")],
    tuning: TuningOption = None,
    tuning_metric: TuningMetric = None,
    tuning_trials: TuningTrials = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Root seed for the validation slice, tuning and the model fit.")
    ] = 42,
    tuning_seed: TuningSeed = None,
    response_transformation: ResponseTransformationOption = ResponseTransformation.NONE,
    measure: Measure = None,
    no_quality_filter: NoQualityFilter = False,
    min_relevance_score: MinRelevanceScore = None,
    min_abs_fold_change: MinAbsFoldChange = None,
    n_jobs: NJobs = 1,
    split_mode: Annotated[
        str,
        typer.Option(
            "--split-mode",
            callback=_check_split_mode,
            help="Split mode the model is meant for: the tuning validation slice holds out whole groups of it, as the "
            "inner validation of a fold of that mode does (whole samples under LSO). Default LPO: random pairs.",
        ),
    ] = "LPO",
) -> None:
    """Train a final model on all pairs of a dataset and save it."""
    from drevalpy._final_model import final_model
    from drevalpy._utils.gpu_monitor import gpu_monitor
    from drevalpy.models import ModelSpec

    spec = ModelSpec.from_name(model)
    search = tuning_from_cli(tuning, tuning_metric, tuning_trials, tuning_seed)
    transformer = get_response_transformation(response_transformation.value)
    quality = quality_from_cli(no_quality_filter, min_relevance_score, min_abs_fold_change)
    with gpu_monitor():
        fitted = final_model(
            spec,
            dataset_from_cli(dataset, measure),
            tuning=search,
            response_transformation=transformer,
            quality=quality,
            seed=seed,
            n_jobs=n_jobs,
            split_mode=split_mode,
        )

    out = UPath(output)
    fitted.save(out / MODEL_FILE)
    typer.echo(f"Model: {fitted.name} trained on {dataset} ({fitted.measure}) -> {out}")
