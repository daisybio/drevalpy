"""XGBoost tabular predictor.

``xgboost`` itself is imported inside ``_make_estimator``: ``drevalpy.registry``
imports this module to register the ``xgboost`` predictor on ``import drevalpy``,
and ``xgboost.compat`` pulls in ``sklearn`` (and through it ``scipy.stats``), which
costs ~0.4s. ``_set_xgboost_thread_defaults()`` still runs at *module* scope,
because the environment has to be prepared before anything anywhere imports
``xgboost`` - including a test's own ``importorskip`` - not merely before this
module's own deferred import. Setting four environment variables is free.
See ``tests/test_import_cost_policy.py``, and the function's docstring for which
platforms get the defaults.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from drevalpy.components.predictors.sklearn_tabular import SklearnTabularPredictor
from drevalpy.registry.predictor import register

_XGBOOST_THREAD_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def _set_xgboost_thread_defaults() -> None:
    """Set single-thread native defaults on macOS before importing XGBoost.

    XGBoost 3.2 can segfault on macOS when PyTorch/OpenMP has already been
    loaded in the same process; in tests this happened during fit and model
    pickle load. On macOS these defaults are applied before importing XGBoost so
    its native runtime initializes single-threaded unless the user has explicitly
    configured thread limits in the environment. On every other platform the
    function returns without touching the environment: there the variables would
    make every native library in the process, torch included, single-threaded.
    See the upstream discussion: https://github.com/dmlc/xgboost/issues/11500
    """
    if sys.platform != "darwin":
        return
    for name, value in _XGBOOST_THREAD_ENV_DEFAULTS.items():
        os.environ.setdefault(name, value)


# Runs at import time, i.e. while `drevalpy.registry` registers builtins, so the
# defaults are in place before any caller reaches `import xgboost`.
_set_xgboost_thread_defaults()


@register(
    "xgboost",
    description="XGBoost regressor on concatenated dense features.",
)
class XGBoostPredictor(SklearnTabularPredictor):
    """XGBoost regressor for dense tabular pair features.

    The defaults are the first grid point of DrEvalPy 1.6.1 ``MultiViewXGBoost``: ``max_depth=10``,
    ``subsample=0.8``, ``colsample_bytree=0.6``, ``reg_alpha=0`` and ``reg_lambda=0.1``. Every
    hyperparameter of that grid is tunable here, ``reg_lambda`` included.
    """

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the hyperparameter space.

        :returns: Search-space specs with a declared default for each parameter; untuned settings are fixed.
        """
        return {
            "n_estimators": {"type": "int", "low": 50, "high": 300, "default": 100},
            "max_depth": {"type": "int", "low": 3, "high": 12, "default": 10},
            "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "default": 0.1},
            "subsample": {"type": "float", "low": 0.5, "high": 1.0, "default": 0.8},
            "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0, "default": 0.6},
            "reg_alpha": {"type": "float", "low": 0.0, "high": 10.0, "default": 0.0},
            "reg_lambda": {"type": "float", "low": 0.0, "high": 10.0, "default": 0.1},
            "random_state": {"type": "fixed", "default": 42},
            "n_jobs": {"type": "fixed", "default": -1},
        }

    def _make_estimator(self) -> Any:
        """Return an unfitted XGBoost regressor.

        :returns: Unfitted ``XGBRegressor`` configured from hyperparameters.
        """
        from xgboost import XGBRegressor

        return XGBRegressor(**self._estimator_params())
