"""The CPUs a fit may use: the one check of a requested count, and the limit every fit runs under.

``n_jobs`` is the number of CPUs a fit may use. A single-drug model fits its drugs in that many worker
processes, each single-threaded (:func:`~drevalpy.components.predictors.abstract.single_drug.run_per_drug`);
every other model fits in the calling process under :func:`cpu_limits`, which keeps the thread pools of
BLAS, OpenMP and joblib at that many threads. Without the limit a library starts one thread per CPU of
the machine: a forest's or LightGBM's ``n_jobs=-1``, XGBoost and OpenBLAS do, and on a machine shared
with other jobs, such as an AWS Batch or Kubernetes node whose containers get CPU shares rather than a
quota, those threads outnumber the CPUs the fit gets and spend most of their time waiting for each
other. The limit changes how long a fit takes, not what it produces beyond the last bits of a sum that a
library splits over its threads.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from drevalpy.errors import InvalidInputError

#: Thread counts of OpenMP (LightGBM, XGBoost, torch), the BLAS builds and joblib's ``n_jobs=-1``, read by a
#: library when it loads.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)
#: The variables that cap each kind of thread pool threadpoolctl limits, by its ``user_api``.
_POOL_VARIABLES = {"openmp": ("OMP_NUM_THREADS",), "blas": ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def check_n_jobs(n_jobs: int) -> None:
    """Reject a CPU count that no fit can use.

    :param n_jobs: Requested number of CPUs.
    :raises InvalidInputError: If it is neither positive nor ``-1`` (all CPUs).
    """
    if n_jobs < 1 and n_jobs != -1:
        raise InvalidInputError(f"n_jobs must be a positive integer or -1 (all CPUs), got {n_jobs}")


def resolve_n_jobs(n_jobs: int) -> int:
    """Return the number of CPUs *n_jobs* stands for.

    ``-1`` is every CPU the process may run on: joblib's count, which honours the CPU affinity, a cgroup quota
    and ``LOKY_MAX_CPU_COUNT``, so inside :func:`cpu_limits` it is the limit in force.

    :param n_jobs: Requested number of CPUs, as :func:`check_n_jobs` accepts it.
    :returns: A positive number of CPUs.
    """
    check_n_jobs(n_jobs)
    if n_jobs != -1:
        return n_jobs
    import joblib

    return joblib.cpu_count()


def _ceiling(value: str | None, cpus: int) -> int:
    """Return *cpus*, or the thread count *value* sets where it is lower.

    :param value: A thread variable as the environment holds it, or ``None`` when unset.
    :param cpus: The limit of the block.
    :returns: The lower of the two; a value that is not a positive count is ignored.
    """
    if value is not None and value.isdigit() and int(value) > 0:
        return min(int(value), cpus)
    return cpus


@contextmanager
def cpu_limits(n_jobs: int) -> Iterator[None]:
    """Keep every thread pool of the calling process at *n_jobs* threads at most, until the block ends.

    Each of :data:`THREAD_VARIABLES` is set to the limit, so a library that loads inside the block starts
    with that many threads and joblib's ``-1`` (a random forest's, LightGBM's) counts that many CPUs. The
    pools of the libraries already loaded are set to it through threadpoolctl. A variable set before the
    block is a ceiling the block keeps to, for the pools it governs as well: a worker that loky made
    single-threaded stays single-threaded, and so does OpenMP where ``xgboost_pred`` defaults it to one
    thread on macOS. The variables and the pools are restored afterwards; a library that loaded inside the
    block keeps the thread count it started with until the next block sets it.

    :param n_jobs: Number of CPUs, as :func:`check_n_jobs` accepts it.
    :yields: Nothing; the limit holds while the block runs.
    """
    from threadpoolctl import threadpool_limits

    cpus = resolve_n_jobs(n_jobs)
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update({name: str(_ceiling(value, cpus)) for name, value in saved.items()})
    limits = {api: min(_ceiling(saved[name], cpus) for name in names) for api, names in _POOL_VARIABLES.items()}
    try:
        with threadpool_limits(limits=limits):
            yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
