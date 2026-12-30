"""Typer option definitions shared by several commands, and the values they resolve to.

The groups: the models (the MODELS argument and the ``-S/-D/-P`` grid), split mode, hyperparameter
tuning (``--tuning``, ``--tuning-metric``, ``--tuning-trials``, ``--tuning-seed``, ``--wandb-project``),
``--response-transformation``, ``--n-jobs``, ``--group-by``, ``--measure``, the curve-quality rule
(``--no-quality-filter``, ``--min-relevance-score``, ``--min-abs-fold-change``) and the FOLD argument.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated

import typer

from drevalpy.data.quality import CurveQuality
from drevalpy.errors import InvalidInputError
from drevalpy.evaluation import Metric
from drevalpy.models.response_transformation import ResponseTransformation
from drevalpy.models.tuning import Tuning

from ._summary import normalize_group_by

if TYPE_CHECKING:
    from drevalpy.data._resolve import DatasetLike
    from drevalpy.models import ModelSpec
    from drevalpy.types import Fold


ModelsArgument = Annotated[
    list[str] | None, typer.Argument(help="Zoo name(s) or recipe(s), such as pca[gene_expression]:elasticNet.")
]
SampleFeaturizerOption = Annotated[
    list[str] | None,
    typer.Option("--sample-featurizer", "-S", help="Sample featurizer recipe for a grid; repeatable."),
]
DrugFeaturizerOption = Annotated[
    list[str] | None,
    typer.Option("--drug-featurizer", "-D", help="Drug featurizer recipe for a grid; repeatable."),
]
PredictorOption = Annotated[
    list[str] | None,
    typer.Option("--predictor", "-P", help="Predictor of a grid; repeatable. Every valid combination is used."),
]
ResponseTransformationOption = Annotated[
    ResponseTransformation,
    typer.Option(
        "--response-transformation",
        case_sensitive=False,
        help="Response transformation fitted on the training scope.",
    ),
]
_DEFAULT_TUNING = Tuning()
_QUALITY = CurveQuality()
TuningOption = Annotated[
    bool | None,
    typer.Option("--tuning/--no-tuning", help="Tune the hyperparameters; a model without a search space is not tuned."),
]
TuningMetric = Annotated[
    Metric | None, typer.Option("--tuning-metric", help=f"Metric to optimize (default: {_DEFAULT_TUNING.metric}).")
]
TuningTrials = Annotated[
    int | None, typer.Option("--tuning-trials", min=1, help=f"Number of trials (default: {_DEFAULT_TUNING.n_trials}).")
]
TuningSeed = Annotated[int | None, typer.Option("--tuning-seed", help="Sampler seed (default: --seed).")]
WandbProject = Annotated[
    str | None,
    typer.Option("--wandb-project", help="Weights & Biases project to log the trials and the final fit to."),
]
NJobs = Annotated[
    int,
    typer.Option(
        "--n-jobs",
        help="CPUs a fit may use; -1 uses all CPUs. A single-drug model fits its per-drug models in that many "
        "worker processes, every other model with that many threads. The results do not depend on it "
        "beyond the last bits of a multithreaded sum.",
    ),
]
NSplits = Annotated[int, typer.Option("--n-splits", "-n", help="Number of CV folds.")]
SplitModeArgument = Annotated[
    str,
    typer.Argument(
        help="Split mode: LPO, LSO, LDO, LTO, LStO, LStOSeen or a registered splitter. "
        "LStOSeen keeps test pairs whose source sample and drug each have training responses."
    ),
]
ValidationRatio = Annotated[
    float,
    typer.Option(
        "--validation-ratio",
        help="Fraction of the training data held out for validation; models that stop early need at least two "
        "validation groups.",
    ),
]
GroupByOption = Annotated[
    str | None,
    typer.Option(
        "--group-by",
        callback=normalize_group_by,
        help="Also print the metrics computed within each group instead of pooled over all pairs: drug, sample, "
        "study, or a sample/drug annotation column of the dataset such as tissue or ncit_class "
        "(`sample:<column>` or `drug:<column>` if a name is on both).",
    ),
]

Measure = Annotated[
    str | None,
    typer.Option(
        "--measure",
        help="Response measure to train and score on: LN_IC50 (the default), pEC50, or any other response layer "
        "of the dataset, such as AUC or IC50. A dataset without an LN_IC50 layer defaults to pEC50.",
    ),
]

NoQualityFilter = Annotated[
    bool,
    typer.Option("--no-quality-filter", help="Keep every pair with a finite response; apply no curve-quality rule."),
]
MinRelevanceScore = Annotated[
    float | None,
    typer.Option(
        "--min-relevance-score",
        help=f"Minimum relevance score of a curve (default: {_QUALITY.min_relevance_score:.4g}).",
    ),
]
MinAbsFoldChange = Annotated[
    float | None,
    typer.Option(
        "--min-abs-fold-change",
        help=f"Minimum absolute log2 fold change of a curve (default: {_QUALITY.min_abs_fold_change}).",
    ),
]


def resolve_model_specs(
    models: list[str], sample: list[str], drug: list[str], predictors: list[str]
) -> list[ModelSpec]:
    """Build the model specs of the MODEL arguments and of the ``-S/-D/-P`` grid, one per name.

    Every grid combination that is skipped as incompatible is noted on stderr.

    :param models: Zoo names or recipes given as models.
    :param sample: Sample featurizer recipes of the grid.
    :param drug: Drug featurizer recipes of the grid.
    :param predictors: Predictors of the grid.
    :returns: The specs in the order given, without a second spec of the same name.
    :raises typer.BadParameter: If neither a model nor a predictor is given, or featurizers are given without a
        predictor.
    """
    from drevalpy.models import ModelSpec, combinations

    if not models and not predictors:
        raise typer.BadParameter("Give at least one model or one --predictor/-P.")
    if (sample or drug) and not predictors:
        raise typer.BadParameter("--sample-featurizer/-S and --drug-featurizer/-D need at least one --predictor/-P.")
    specs = [ModelSpec.from_name(m) for m in models]
    if predictors:
        grid = combinations(sample=sample, drug=drug, predictors=predictors)
        for skipped in grid.skipped:
            typer.echo(f"Skipped {skipped.recipe}: {skipped.reason}", err=True)
        specs.extend(grid.specs)
    unique: dict[str, ModelSpec] = {}
    for spec in specs:
        unique.setdefault(spec.name, spec)
    return list(unique.values())


def tuning_from_cli(
    tuning: bool | None,
    metric: Metric | None,
    trials: int | None,
    seed: int | None,
) -> Tuning | None:
    """Build the tuning the command-line options ask for.

    :param tuning: ``--tuning/--no-tuning``: whether to tune; ``None`` (neither given) tunes.
    :param metric: ``--tuning-metric``, or ``None`` for the default metric of :class:`~drevalpy.Tuning`.
    :param trials: ``--tuning-trials``, or ``None`` for the default number of trials.
    :param seed: ``--tuning-seed``, or ``None`` for the root seed.
    :returns: The tuning, or ``None`` for ``--no-tuning``.
    """
    if tuning is False:
        return None
    given = {"metric": metric, "n_trials": trials, "seed": seed}
    return Tuning(**{name: value for name, value in given.items() if value is not None})


def dataset_from_cli(dataset: DatasetLike, measure: str | None) -> DatasetLike:
    """Apply ``--measure`` to the dataset a command was given.

    :param dataset: The DATASET argument: a name or ``.h5mu`` path, or the dataset already loaded for the grouping.
    :param measure: ``--measure``, or ``None`` to keep the dataset's own measure.
    :returns: *dataset* itself without a measure, else the loaded dataset with that response measure
        (:meth:`~drevalpy.types.data.dataset.Dataset.with_measure`).
    """
    if measure is None:
        return dataset
    from drevalpy.data._resolve import resolve_dataset

    return resolve_dataset(dataset).with_measure(measure)


def quality_from_cli(
    no_filter: bool,
    min_relevance_score: float | None,
    min_abs_fold_change: float | None,
) -> CurveQuality:
    """Build the curve-quality rule the command-line options ask for.

    :param no_filter: ``--no-quality-filter``: no rule at all.
    :param min_relevance_score: ``--min-relevance-score``, or ``None`` for the default threshold.
    :param min_abs_fold_change: ``--min-abs-fold-change``, or ``None`` for the default threshold.
    :returns: ``CurveQuality.off()``, or the default :class:`CurveQuality` with every given threshold replaced.
    :raises typer.BadParameter: If *no_filter* is combined with a threshold.
    """
    overrides = {
        "min_relevance_score": min_relevance_score,
        "min_abs_fold_change": min_abs_fold_change,
    }
    given = {name: value for name, value in overrides.items() if value is not None}
    if no_filter and given:
        flags = ", ".join("--" + name.replace("_", "-") for name in given)
        raise typer.BadParameter(f"{flags} cannot be combined with --no-quality-filter.")
    if no_filter:
        return CurveQuality.off()
    return replace(_QUALITY, **given)


def fold_from_cli(path: str) -> Fold:
    """Read the FOLD argument: a fold file that ``drevalpy split`` or ``drevalpy robustness`` wrote.

    :param path: Path to the fold ``.npz`` file.
    :returns: The fold.
    :raises InvalidInputError: If the file records no split mode, as a fold that was not made by a split.
    """
    from drevalpy.types import Fold

    fold = Fold.load(path)
    if not fold.split_mode:
        raise InvalidInputError(f"{path} records no split_mode; is it a fold written by 'drevalpy split'?")
    return fold
