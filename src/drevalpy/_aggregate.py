"""Gather runs into one experiment: ``drevalpy.aggregate`` and the ``drevalpy aggregate`` command."""

from __future__ import annotations

from collections.abc import Sequence

from drevalpy.types.results import ExperimentResult, RunResult


def aggregate(runs: Sequence[RunResult | str]) -> ExperimentResult:
    """Collect runs, such as the files of runs fitted as separate jobs, into one experiment.

    :param runs: Runs, or the paths of run files written by ``RunResult.save``; paths are loaded with
        :meth:`~drevalpy.types.results.RunResult.load`.
    :returns: The runs as one :class:`~drevalpy.types.results.ExperimentResult`.
    """
    return ExperimentResult([RunResult.load(run) if isinstance(run, str) else run for run in runs])
