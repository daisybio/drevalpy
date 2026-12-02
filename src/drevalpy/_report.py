"""Report on an experiment: ``drevalpy.report`` and the ``drevalpy report`` command."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from drevalpy.types.results import ExperimentResult
    from drevalpy.visualization.report import Report


def report(
    experiment: ExperimentResult,
    *,
    title: str = "Drug Response Evaluation",
    reference_model: str | None = None,
) -> Report:
    """Build the MultiQC report of an experiment, with the plots that apply to its runs.

    MultiQC and matplotlib load on the first call, not on ``import drevalpy``. Nothing is written until
    :meth:`~drevalpy.visualization.report.Report.save`, which writes the HTML into a directory.

    :param experiment: The experiment to report on.
    :param title: Report title.
    :param reference_model: Name of a model to normalize every metric against; ``None`` reports the raw metrics.
    :returns: The report; ``report(experiment).save("report")`` writes it.
    """
    from drevalpy.visualization.report import build_report

    return build_report(experiment, title=title, reference_model=reference_model)
