"""Shared batch factory and numerical-reference helpers for the literature predictor tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import numpy as np

from drevalpy._utils.seed import seed_everything
from drevalpy.types.data.feature_block import FeatureBlock, FeaturizerOutput
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.data.response_table import ResponseTable
from drevalpy.types.data.training_context import TrainingContext
from tests._round_trip import pickle_round_trip
from tests.components.predictors._helpers import with_stopping
from tests.models.synthetic_fixtures import multi_drug_response

SAMPLE_IDS = np.array(["cl1", "cl2"])
DRUG_IDS = np.array(["d1", "d2"])

#: Tiny fits run many float32 updates, so CPU architectures drift apart by up to
#: ~2e-6 relative; the references mix macOS arm64 and x86_64 captures. Single
#: forward passes keep the strict 1e-6 bound in ``_assert_array_payload_matches``.
TRAINING_TOLERANCE = {"rtol": 1e-4, "atol": 1e-6}


#: The seed every frozen reference in ``_reference/`` was recorded with.
REFERENCE_SEED = 0


def seed_literature() -> None:
    """Seed every RNG with the reference seed and pin torch to one thread, as the references were recorded."""
    import torch

    seed_everything(REFERENCE_SEED)
    torch.set_num_threads(1)


def trainable_parameter_vector(module: Any) -> np.ndarray:
    values = [parameter.detach().cpu().numpy().ravel() for parameter in module.parameters() if parameter.requires_grad]
    vector = np.concatenate(values)
    assert vector.size
    assert np.isfinite(vector).all()
    return vector


def assert_trainable_parameters_changed(initial: np.ndarray, fitted_module: Any) -> None:
    fitted = trainable_parameter_vector(fitted_module)
    assert fitted.shape == initial.shape
    assert not np.array_equal(initial, fitted)


def assert_training_predictions(model: str, actual: Any) -> None:
    from tests.components.predictors.literature._reference.loader import load_training

    expected = load_training()[model]
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), **TRAINING_TOLERANCE)


def assert_training_checkpoint_score(model: str, actual: Any) -> None:
    from tests.components.predictors.literature._reference.loader import load_training

    expected = load_training()[f"{model}_checkpoint_score"]
    np.testing.assert_allclose(float(actual), float(expected), **TRAINING_TOLERANCE)


def assert_corrected_training_result(correction: str, predictions: Any, checkpoint_score: Any = None) -> None:
    from tests.components.predictors.literature._reference.loader import load_correction

    expected = load_correction(correction)
    np.testing.assert_allclose(np.asarray(predictions), np.asarray(expected["predictions"]), **TRAINING_TOLERANCE)
    if checkpoint_score is not None:
        np.testing.assert_allclose(float(checkpoint_score), float(expected["checkpoint_score"]), **TRAINING_TOLERANCE)


def train_validation_batch(
    sample_blocks: dict[str, FeatureBlock], drug_blocks: dict[str, FeatureBlock], checkpoint_dir: Any
) -> PredictorInput:
    """Build a batch of two training samples by two drugs with a validation pair per drug for early stopping.

    :param sample_blocks: Per-sample blocks over the entities ``train-1, train-2, val-1, val-2``.
    :param drug_blocks: Per-drug blocks over ``d1, d2``.
    :param checkpoint_dir: Checkpoint directory carried in the training context.
    :returns: The training batch with its early-stopping response attached.
    """
    drug_ids = np.array(["d1", "d2"])
    training = ResponseTable(
        response=np.array([-1.0, 0.5, 1.5, 3.0], dtype=np.float32),
        sample_ids=np.array(["train-1", "train-1", "train-2", "train-2"]),
        drug_ids=np.array(["d1", "d2", "d1", "d2"]),
    )
    validation = ResponseTable(
        response=np.array([0.25, 2.25], dtype=np.float32), sample_ids=np.array(["val-1", "val-2"]), drug_ids=drug_ids
    )
    batch = PredictorInput(
        training,
        sample=FeaturizerOutput(np.array(["train-1", "train-2", "val-1", "val-2"]), sample_blocks),
        drug=FeaturizerOutput(drug_ids, drug_blocks),
        training_context=TrainingContext(checkpoint_dir=checkpoint_dir),
    )
    return with_stopping(batch, validation)


def entity_pair_batch(
    sample: FeaturizerOutput,
    drug: FeaturizerOutput,
    sample_ids: Any,
    drug_ids: Any,
    *,
    response: np.ndarray | None = None,
    early_stopping: bool = False,
    checkpoint_dir: Any = None,
) -> PredictorInput:
    """Pair named entities of two feature tables; *early_stopping* attaches the shared validation pairs."""
    stopping = ResponseTable(
        response=np.array([0.5, 1.5], dtype=np.float32),
        sample_ids=np.array(["v0", "v1"]),
        drug_ids=np.array(["d0", "d1"]),
    )
    batch = PredictorInput(
        ResponseTable(
            response=np.zeros(len(sample_ids), dtype=np.float32) if response is None else response,
            sample_ids=np.asarray(sample_ids),
            drug_ids=np.asarray(drug_ids),
        ),
        sample=sample,
        drug=drug,
        training_context=TrainingContext()
        if checkpoint_dir is None
        else TrainingContext(checkpoint_dir=checkpoint_dir),
    )
    return with_stopping(batch, stopping if early_stopping else None)


def tuned_extremes(predictor_class: Any) -> list[tuple[str, Any]]:
    """Return every tuned dimension of *predictor_class* at both ends of its range, as ``(name, value)`` pairs.

    A float or int entry gives ``low`` and ``high``, a power-of-two entry ``2**low`` and ``2**high``, a categorical
    entry its first and last choice; fixed entries give nothing.

    :param predictor_class: A predictor class declaring ``get_hyperparameter_space``.
    :returns: The values to fit at, to catch a shape or memory failure at a corner of the search space.
    """
    points: list[tuple[str, Any]] = []
    for name, spec in predictor_class.get_hyperparameter_space().items():
        kind = spec.get("type", "categorical")
        if kind == "fixed":
            continue
        if kind == "categorical":
            points += [(name, spec["choices"][0]), (name, spec["choices"][-1])]
        elif kind == "pow2":
            points += [(name, 2 ** spec["low"]), (name, 2 ** spec["high"])]
        else:
            points += [(name, spec["low"]), (name, spec["high"])]
    return points


def finite_predictions(predictor: Any, batch: PredictorInput) -> np.ndarray:
    predictions = np.asarray(predictor.predict(batch))
    assert np.isfinite(predictions).all()
    assert np.isfinite(np.mean((predictions - batch.response) ** 2))
    return predictions


def assert_pickle_round_trip(
    predictor: Any, batch: PredictorInput, predictions: np.ndarray, *, rtol: float = 1e-5, atol: float = 1e-5
) -> Any:
    restored = pickle_round_trip(predictor)
    assert restored.is_fitted()
    np.testing.assert_allclose(restored.predict(batch), predictions, rtol=rtol, atol=atol)
    return restored


def single_drug_omics_batch(checkpoint_dir: Any, n_training: int = 6) -> PredictorInput:
    """Build one drug's omics batch with *n_training* training pairs and two early-stopping pairs.

    :param checkpoint_dir: Checkpoint directory carried in the training context.
    :param n_training: Training pairs; their responses repeat the six of the default batch, which stays as recorded.
    :returns: The batch with its early-stopping response attached.
    """
    rng = np.random.default_rng(2025)
    sample_ids = np.array([*(f"train-{idx}" for idx in range(n_training)), "val-0", "val-1"])
    training = ResponseTable(
        response=np.resize(np.array([0.0, 0.02, 0.3, 0.7, 0.98, 1.0], dtype=np.float32), n_training),
        sample_ids=sample_ids[:n_training],
        drug_ids=np.repeat("d1", n_training),
    )
    validation = ResponseTable(
        response=np.array([0.15, 0.85], dtype=np.float32),
        sample_ids=sample_ids[n_training:],
        drug_ids=np.repeat("d1", 2),
    )
    widths = {"gene_expression": 6, "mutations": 5, "copy_number_variation_gistic": 4}
    blocks = {
        name: FeatureBlock(rng.normal(size=(n_training + 2, width)).astype(np.float32))
        for name, width in widths.items()
    }
    batch = PredictorInput(
        training,
        sample=FeaturizerOutput(sample_ids, blocks),
        drug=FeaturizerOutput(np.array(["d1"]), {"oneHot": FeatureBlock(np.ones((1, 1), dtype=np.float32))}),
        training_context=TrainingContext(checkpoint_dir=checkpoint_dir),
    )
    return with_stopping(batch, validation)


@contextmanager
def preserved_global_state() -> Iterator[None]:
    """Restore the Python, numpy and torch RNG states, the determinism flags and the thread count on exit."""
    import random

    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    deterministic = torch.are_deterministic_algorithms_enabled()
    deterministic_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    thread_count = torch.get_num_threads()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        torch.use_deterministic_algorithms(deterministic, warn_only=deterministic_warn_only)
        torch.set_num_threads(thread_count)


@contextmanager
def _isolated_reference_rng() -> Iterator[None]:
    import torch

    with preserved_global_state():
        seed_literature()
        torch.use_deterministic_algorithms(True)
        yield


def _array_payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "values": array.tolist()}


@lru_cache(maxsize=1)
def _current_reference_sequence() -> dict[str, Any]:
    import torch
    from torch_geometric.data import Data

    from drevalpy.components.predictors.druggnn.network import DrugGraphNet
    from drevalpy.components.predictors.literature._omics import _realign_omic_matrix
    from drevalpy.components.predictors.literature.dipk.model_utils import Predictor as DIPKNetwork
    from drevalpy.components.predictors.literature.molir.utils import generate_triplets_indices
    from drevalpy.components.predictors.literature.pharmaformer.model_utils import CombinedModel
    from drevalpy.components.predictors.literature.precily.model_utils import PrecilyNetwork
    from drevalpy.components.predictors.literature.sparsego.network import SparseLinearNew
    from drevalpy.components.predictors.literature.srmf.predictor import SRMFPredictor
    from drevalpy.components.predictors.literature.superfeltr.utils import SuperFELTEncoder

    result: dict[str, Any] = {}
    with _isolated_reference_rng(), torch.no_grad():
        graph = Data(
            x=torch.randn(6, 5),
            edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long),
            batch=torch.tensor([0, 0, 0, 1, 1, 1]),
        )
        sample = torch.randn(2, 7)
        druggnn = DrugGraphNet(num_node_features=5, num_sample_features=7, hidden_dim=8, dropout=0.0).eval()
        result["druggnn"] = _array_payload(druggnn(graph, sample))

        pharmaformer = CombinedModel(
            gene_input_size=6,
            gene_hidden_size=8,
            drug_hidden_size=8,
            feature_dim=4,
            nhead=2,
            num_layers=1,
            dim_feedforward=8,
            dropout=0.0,
        ).eval()
        result["pharmaformer"] = _array_payload(pharmaformer(torch.randn(2, 6), torch.randn(2, 128)))

        precily = PrecilyNetwork(input_dim=8, dropout=0.0).eval()
        result["precily"] = _array_payload(precily(torch.randn(2, 8)))

        sparsego = SparseLinearNew(
            in_features=2,
            out_features=2,
            connectivity=torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        ).eval()
        result["sparsego"] = _array_payload(sparsego(torch.tensor([[1.0, 2.0]])))

        dipk = DIPKNetwork(
            heads=1,
            fc_layer_num=3,
            fc_layer_dim=[8, 8, 8, 8, 8, 8],
            dropout_rate=0.0,
        ).eval()
        result["dipk"] = _array_payload(
            dipk(torch.randn(2, 3, 768), torch.randn(2, 512), torch.randn(2, 512), torch.ones(2, 3))
        )

        result["molir"] = _array_payload(
            _realign_omic_matrix(
                np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
                ["g1", "g2"],
                ["g0", "g1", "g2"],
            )
        )
        positive, negative = generate_triplets_indices(
            np.array([0.0, 0.2, 0.8, 1.0]),
            positive_range=0.1,
            negative_range=1.0,
            random_seed=REFERENCE_SEED,
        )
        result["molir_triplets"] = {
            "positive": np.asarray(positive).tolist(),
            "negative": np.asarray(negative).tolist(),
        }

        # The weights the reference was recorded with; the defaults are the published ones since.
        srmf = SRMFPredictor(
            {"K": 2, "max_iter": 2, "seed": REFERENCE_SEED, "lambda_l": 0.01, "lambda_d": 0.0, "lambda_c": 0.01}
        )
        factors = srmf._cmf(
            np.ones((2, 3), dtype=np.float64),
            np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=np.float64),
            np.eye(2, dtype=np.float64),
            np.eye(3, dtype=np.float64),
        )
        result["srmf"] = {"u": _array_payload(factors[0]), "v": _array_payload(factors[1])}

        encoder = SuperFELTEncoder(
            input_size=6,
            hpams={
                "dropout_rate": 0.0,
                "margin": 1.0,
                "learning_rate": 0.01,
                "weight_decay": 0.01,
                "out_dim_expr_encoder": 4,
                "out_dim_mutation_encoder": 3,
                "out_dim_cnv_encoder": 2,
                "epochs": 1,
                "mini_batch": 2,
            },
            omic_type="gene_expression",
            ranges=(0.1, 1.0),
        ).eval()
        result["superfeltr"] = _array_payload(encoder(torch.randn(2, 6)))
    return result


def _assert_array_payload_matches(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual["shape"] == expected["shape"]
    assert actual["dtype"] == expected["dtype"]
    np.testing.assert_allclose(actual["values"], expected["values"], rtol=1e-6, atol=1e-7)


def assert_frozen_reference(model: str) -> None:
    from tests.components.predictors.literature._reference.loader import load_reference

    expected = load_reference()
    actual = _current_reference_sequence()
    if model == "srmf":
        for factor in ("u", "v"):
            _assert_array_payload_matches(actual[model][factor], expected[model][factor])
    else:
        _assert_array_payload_matches(actual[model], expected[model])
    if model == "molir":
        assert actual["molir_triplets"] == expected["molir_triplets"]


def two_by_two_batch(
    *,
    sample_blocks: dict[str, FeatureBlock],
    drug_blocks: dict[str, FeatureBlock],
    response: ResponseTable | None = None,
    early_stopping: ResponseTable | None = None,
    checkpoint_dir: Any = ".",
) -> PredictorInput:
    response = multi_drug_response() if response is None else response
    batch = PredictorInput(
        response,
        FeaturizerOutput(SAMPLE_IDS, sample_blocks),
        FeaturizerOutput(DRUG_IDS, drug_blocks),
        training_context=TrainingContext(checkpoint_dir=checkpoint_dir),
    )
    return with_stopping(batch, early_stopping)


def early_stopping() -> ResponseTable:
    return ResponseTable(
        response=np.array([1.5, 2.5]),
        sample_ids=SAMPLE_IDS,
        drug_ids=DRUG_IDS,
    )
