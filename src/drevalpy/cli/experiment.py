"""``drevalpy experiment`` command."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.data.splitters._split import DEFAULT_N_SPLITS, DEFAULT_SEED, DEFAULT_VALIDATION_RATIO
from drevalpy.models.response_transformation import ResponseTransformation, get_response_transformation
from drevalpy.types.enums import OnError, RandomizationMode, RandomizationType

from ._options import (
    DrugFeaturizerOption,
    GroupByOption,
    Measure,
    MinAbsFoldChange,
    MinRelevanceScore,
    ModelsArgument,
    NJobs,
    NoQualityFilter,
    NSplits,
    PredictorOption,
    ResponseTransformationOption,
    SampleFeaturizerOption,
    TuningMetric,
    TuningOption,
    TuningSeed,
    TuningTrials,
    ValidationRatio,
    WandbProject,
    dataset_from_cli,
    quality_from_cli,
    resolve_model_specs,
    tuning_from_cli,
)
from ._summary import format_grouped_summary, resolve_group_by_dataset


def experiment_cmd(
    models: ModelsArgument = None,
    *,
    dataset: Annotated[
        str, typer.Argument(help="Dataset name or .h5mu path; `drevalpy concat` joins several studies.")
    ],
    split_mode: Annotated[str, typer.Argument(help="Split mode: LPO, LSO, LDO, LTO, LStO.")],
    n_splits: NSplits = DEFAULT_N_SPLITS,
    validation_ratio: ValidationRatio = DEFAULT_VALIDATION_RATIO,
    output: Annotated[
        str,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for results. Each run is saved when it finishes, and rerunning the same command "
            "resumes a killed run.",
        ),
    ] = "results",
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Delete the drevalpy results in --output first; needed when an experiment with other settings "
            "wrote them. Other files in the directory are kept.",
        ),
    ] = False,
    tuning: TuningOption = None,
    tuning_metric: TuningMetric = None,
    tuning_trials: TuningTrials = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Root seed for folds, tuning, feature randomization, and model fits.")
    ] = DEFAULT_SEED,
    tuning_seed: TuningSeed = None,
    randomization_modes: Annotated[
        list[RandomizationMode] | None,
        typer.Option(
            "--randomization-modes", case_sensitive=False, help="Randomization mode(s): SVRC, SVCC, SVRD, SVCD."
        ),
    ] = None,
    randomization_type: Annotated[
        RandomizationType, typer.Option("--randomization-type", case_sensitive=False, help="How to randomize the view.")
    ] = RandomizationType.PERMUTATION,
    robustness_repeats: Annotated[
        int, typer.Option("--robustness-repeats", help="Robustness repeats per fold (0 = none).")
    ] = 0,
    response_transformation: ResponseTransformationOption = ResponseTransformation.NONE,
    group_by: GroupByOption = None,
    sample_featurizer: SampleFeaturizerOption = None,
    drug_featurizer: DrugFeaturizerOption = None,
    predictor: PredictorOption = None,
    on_error: Annotated[
        OnError,
        typer.Option(
            "--on-error",
            case_sensitive=False,
            help="`record` keeps going when a run raises, and lists the failures at the end; `raise` stops at the "
            "first error.",
        ),
    ] = OnError.RECORD,
    measure: Measure = None,
    no_quality_filter: NoQualityFilter = False,
    min_relevance_score: MinRelevanceScore = None,
    min_abs_fold_change: MinAbsFoldChange = None,
    wandb_project: WandbProject = None,
    n_jobs: NJobs = 1,
) -> None:
    """Run the full evaluation pipeline."""
    from drevalpy._experiment import experiment
    from drevalpy._utils.gpu_monitor import gpu_monitor
    from drevalpy.types.results.failure import ExperimentFailedError

    transformer = get_response_transformation(response_transformation.value)
    model_specs = resolve_model_specs(models or [], sample_featurizer or [], drug_featurizer or [], predictor or [])
    group_dataset = resolve_group_by_dataset(group_by, [dataset])
    with gpu_monitor():
        result = experiment(
            models=model_specs,
            dataset=dataset_from_cli(dataset if group_dataset is None else group_dataset, measure),
            split_mode=split_mode,
            n_splits=n_splits,
            validation_ratio=validation_ratio,
            randomization_modes=randomization_modes or (),
            randomization_type=randomization_type,
            seed=seed,
            tuning=tuning_from_cli(tuning, tuning_metric, tuning_trials, tuning_seed),
            robustness_repeats=robustness_repeats,
            response_transformation=transformer,
            quality=quality_from_cli(no_quality_filter, min_relevance_score, min_abs_fold_change),
            wandb_project=wandb_project,
            on_error=on_error,
            n_jobs=n_jobs,
            output_dir=output,
            overwrite=overwrite,
        )

    typer.echo(f"Wrote experiment results to {UPath(output)}")
    typer.echo(repr(result))
    if group_by is not None:
        typer.echo(format_grouped_summary(result, group_by, group_dataset))
    if result.failures:
        raise ExperimentFailedError(result.failures)
