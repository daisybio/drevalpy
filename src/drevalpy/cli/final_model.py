"""``drevalpy final-model`` command."""

from __future__ import annotations

import json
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
    quality_from_cli,
    tuning_from_cli,
)

#: File of the model directory that holds the checkpoint.
MODEL_FILE = "model.zip"
#: File of the model directory that records how the model was trained.
METADATA_FILE = "metadata.json"


def final_model_cmd(
    model: Annotated[str, typer.Argument(help="Zoo name or recipe, such as ElasticNet or pca[gene_expression]:ridge.")],
    dataset: Annotated[str, typer.Argument(help="Dataset name or .h5mu path; every observed pair is used.")],
    output: Annotated[
        str, typer.Option("--output", "-o", help="Model directory to create; it receives model.zip and metadata.json.")
    ],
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
) -> None:
    """Train a final model on all pairs of a dataset and save it."""
    from drevalpy import __version__
    from drevalpy._final_model import final_model
    from drevalpy.data._resolve import resolve_dataset
    from drevalpy.models import ModelSpec

    spec = ModelSpec.from_name(model)
    search = tuning_from_cli(tuning, tuning_metric, tuning_trials, tuning_seed)
    transformer = get_response_transformation(response_transformation.value)
    quality = quality_from_cli(no_quality_filter, min_relevance_score, min_abs_fold_change)
    data = resolve_dataset(dataset)
    if measure is not None:
        data = data.with_measure(measure)
    fitted = final_model(
        spec,
        data,
        tuning=search,
        response_transformation=transformer,
        quality=quality,
        seed=seed,
        n_jobs=n_jobs,
    )

    out = UPath(output)
    out.mkdir(parents=True, exist_ok=True)
    fitted.save(out / MODEL_FILE)
    metadata = {
        "model_name": fitted.name,
        "dataset_name": data.name,
        "measure": fitted.measure,
        "seed": seed,
        "response_transformation": response_transformation.value,
        "tuning": None if search is None else search.to_metadata(seed),
        "drevalpy_version": __version__,
    }
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Model: {fitted.name} trained on {data.name} ({fitted.measure}) -> {out}")
