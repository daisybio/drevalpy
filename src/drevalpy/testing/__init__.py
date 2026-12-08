"""Test utilities for drevalpy plugins and components.

Everything a plugin's test suite needs to exercise its own components without a
downloaded dataset, beside the in-memory dataset of :func:`drevalpy.synthetic`:

* :func:`build_synthetic_input` - a featurized :class:`~drevalpy.plugin.PredictorInput` a predictor can train on.
* :func:`check_plugin` - assert the plugin's entry point loaded and its
  components resolve through the registries.
* The ``check_*`` functions in :mod:`drevalpy.testing.conformance` - assert a
  featurizer or predictor instantiates, fits and transforms, that a fitted one
  round-trips through a pickle, and that a single-drug predictor predicts NaN for
  a drug it was not trained on.
* The checks of the transductive contract: ``check_predictor_label_blind`` (a prediction does not read the
  response), ``check_predictor_inductive`` and ``check_featurizer_inductive`` (a component not declared
  ``transductive`` depends on no entity or pair beyond its own; pass ``strict=False`` to warn instead of
  fail) and the two ``check_*_transductive_gate`` checks (only a transductive component receives the
  unlabelled entities).
* ``build_synthetic_input(..., unlabelled=...)`` builds the input of a transductive fit.

This is shipped in the wheel rather than kept in drevalpy's own ``tests/`` tree
precisely so third-party plugins can import it.
"""

from ._inductive import (
    check_featurizer_inductive,
    check_featurizer_transductive_gate,
    check_predictor_inductive,
    check_predictor_label_blind,
    check_predictor_transductive_gate,
)
from ._support import ConformanceError, feature_source_for
from .conformance import (
    FEATURIZER_CHECKS,
    PREDICTOR_CHECKS,
    check_featurizer_fit_transform,
    check_featurizer_instantiates,
    check_featurizer_pickle_round_trip,
    check_predictor_fit_predict,
    check_predictor_instantiates,
    check_predictor_pickle_round_trip,
    check_predictor_single_drug_routing,
)
from .inputs import build_synthetic_input, observed_pairs
from .plugins import ENTRY_POINT_GROUP, PluginCheckError, PluginReport, check_plugin

__all__ = [
    "ConformanceError",
    "ENTRY_POINT_GROUP",
    "FEATURIZER_CHECKS",
    "PREDICTOR_CHECKS",
    "PluginCheckError",
    "PluginReport",
    "build_synthetic_input",
    "check_featurizer_fit_transform",
    "check_featurizer_inductive",
    "check_featurizer_instantiates",
    "check_featurizer_pickle_round_trip",
    "check_featurizer_transductive_gate",
    "check_plugin",
    "check_predictor_fit_predict",
    "check_predictor_inductive",
    "check_predictor_instantiates",
    "check_predictor_label_blind",
    "check_predictor_pickle_round_trip",
    "check_predictor_single_drug_routing",
    "check_predictor_transductive_gate",
    "feature_source_for",
    "observed_pairs",
]
