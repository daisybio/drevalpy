"""LightGBM tabular predictor.

``lightgbm`` is imported inside ``_make_estimator``: ``drevalpy.registry`` imports
this module to register the ``lightgbm`` predictor on ``import drevalpy``, and
``lightgbm.compat`` pulls in ``sklearn`` (and through it ``scipy.stats``), which
costs ~0.39s. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import Any

from drevalpy.components.predictors.sklearn_tabular import SklearnTabularPredictor
from drevalpy.registry.predictor import register


@register(
    "lightgbm",
    description="LightGBM regressor on concatenated dense features.",
)
class LightGBMPredictor(SklearnTabularPredictor):
    """LightGBM regressor for dense tabular pair features.

    The defaults are the first grid point of DrEvalPy 1.6.1 ``MultiViewLightGBM``: ``num_leaves=31``,
    ``subsample=0.8``, ``colsample_bytree=0.6``, ``reg_alpha=0`` and ``reg_lambda=0``.
    """

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the hyperparameter space.

        :returns: Search-space specs with a declared default for each parameter; untuned settings are fixed.
        """
        return {
            "n_estimators": {"type": "int", "low": 50, "high": 300, "default": 100},
            "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True, "default": 0.1},
            "max_depth": {"type": "int", "low": 3, "high": 12, "default": 6},
            "num_leaves": {"type": "int", "low": 15, "high": 255, "default": 31},
            "subsample": {"type": "float", "low": 0.5, "high": 1.0, "default": 0.8},
            "colsample_bytree": {"type": "float", "low": 0.5, "high": 1.0, "default": 0.6},
            "reg_alpha": {"type": "float", "low": 0.0, "high": 10.0, "default": 0.0},
            "reg_lambda": {"type": "float", "low": 0.0, "high": 10.0, "default": 0.0},
            "random_state": {"type": "fixed", "default": 42},
            "n_jobs": {"type": "fixed", "default": -1},
        }

    def _make_estimator(self) -> Any:
        """Return an unfitted LightGBM regressor.

        :returns: Unfitted ``LGBMRegressor`` configured from hyperparameters.
        """
        import lightgbm as lgb

        return lgb.LGBMRegressor(**self._estimator_params(), verbosity=-1)
