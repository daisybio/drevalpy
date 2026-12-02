"""Gather runs into one experiment: ``drevalpy.aggregate`` and the ``drevalpy aggregate`` command."""

from __future__ import annotations

from collections.abc import Sequence

from drevalpy.types.results import ExperimentResult, RunResult
from drevalpy.types.results.failure import RunFailure


def aggregate(runs: Sequence[RunResult], *, failures: Sequence[RunFailure] = ()) -> ExperimentResult:
    """Collect runs, such as runs fitted as separate jobs, into one experiment.

    :param runs: Runs, such as those read with :meth:`~drevalpy.types.results.RunResult.load`.
    :param failures: Runs that raised, kept on the experiment as ``failures``. :func:`~drevalpy.experiment` passes
        the ones it recorded; the ``drevalpy aggregate`` command has no such option, because the workflow manager
        reports a failed job.
    :returns: The runs as one :class:`~drevalpy.types.results.ExperimentResult`.
    """
    return ExperimentResult(list(runs), failures)
