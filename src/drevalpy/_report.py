"""Report on an experiment: ``drevalpy.report`` and the ``drevalpy report`` command."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from upath import UPath

    from drevalpy.types.results import ExperimentResult


def report(
    experiment: ExperimentResult,
    output_dir: str | UPath,
    *,
    title: str = "Drug Response Evaluation",
    reference_model: str | None = None,
) -> None:
    """Write the MultiQC report of an experiment, with the plots that apply to its runs.

    MultiQC and matplotlib load on the first call, not on ``import drevalpy``.

    :param experiment: The experiment to report on.
    :param output_dir: Directory the report is written to; created when missing.
    :param title: Report title.
    :param reference_model: Name of a model to normalize every metric against; ``None`` reports the raw metrics.
    """
    from drevalpy.visualization.report import create_report

    create_report(experiment, output_dir, title=title, reference_model=reference_model)
