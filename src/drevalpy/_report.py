"""Report on an experiment: ``drevalpy.report`` and the ``drevalpy report`` command."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from upath import UPath

    from drevalpy.types.results import ExperimentResult


def report(
    experiment: ExperimentResult | str,
    output_dir: str | UPath,
    *,
    title: str = "Drug Response Evaluation",
    reference_model: str | None = None,
) -> None:
    """Write the MultiQC report of an experiment, with the plots that apply to its runs.

    MultiQC and matplotlib load on the first call, not on ``import drevalpy``.

    :param experiment: The experiment to report on, or the path of a directory written by
        :meth:`~drevalpy.types.results.ExperimentResult.save`. A path is loaded without the predictions of the tuning
        trials, which no plot reads and which outweigh the fold predictions they belong to.
    :param output_dir: Directory the report is written to; created when missing.
    :param title: Report title.
    :param reference_model: Name of a model to normalize every metric against; ``None`` reports the raw metrics.
    """
    from drevalpy.types.results import ExperimentResult
    from drevalpy.visualization.report import create_report

    # The loaded experiment is passed inline rather than through a local, so ``create_report`` holds the only
    # reference and can release the pre-normalization copy.
    create_report(
        ExperimentResult.load(experiment, with_trials=False) if isinstance(experiment, str) else experiment,
        output_dir,
        title=title,
        reference_model=reference_model,
    )
