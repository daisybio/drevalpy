"""Results of runs, models and experiments, the identity of a run, and the error raised when runs failed.

The names below are the ones user code imports to load results, build one by hand or catch the error;
:class:`~drevalpy.types.results.run.TrialResult` and
:class:`~drevalpy.types.results.failure.RunFailure` are only handed out, so they stay
in their defining modules.
"""

from ._identity import RunIdentity
from .experiment import ExperimentResult
from .failure import ExperimentFailedError
from .model import ModelResult
from .run import RunResult

__all__ = ["ExperimentFailedError", "ExperimentResult", "ModelResult", "RunIdentity", "RunResult"]
