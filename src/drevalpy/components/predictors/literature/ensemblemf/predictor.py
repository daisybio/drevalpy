"""EnsembleMF block literature predictor.

An ensembled two-tower matrix factorization over sample gene expression and drug
fingerprints. ``torch``, ``.network`` and ``.training`` are imported inside the methods
that need them: ``drevalpy.registry`` imports this module to register the ``ensembleMF``
predictor on ``import drevalpy``, so a module-scope ``import torch`` would put the
training stack on the startup path of every CLI invocation. See
``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from drevalpy.components.predictors.abstract.base import Predictor
from drevalpy.components.predictors.inputs import Inputs
from drevalpy.components.predictors.literature._torch_training import DevicePicklingMixin
from drevalpy.execution._training_log import fit_scope
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import register
from drevalpy.types.data.feature_source import Side
from drevalpy.types.data.predictor_input import PredictorInput
from drevalpy.types.enums import Accelerator

if TYPE_CHECKING:
    import torch

    from .network import MFNet
    from .training import PairTensors

_REFERENCE = LiteratureReference(
    repo_url="https://github.com/daisybio/drevalpy",
    citation_doi="10.1038/s41467-026-72903-w",
    citation_text=(
        "EnsembleMF was contributed to DrEvalPy in pull request 458 and has no publication of its own; "
        "the DOI above is the DrEval paper (Bernett et al., Nature Communications 2026) that describes the "
        "framework."
    ),
    deviations=(
        "Learning rate (1e-4 to 1e-3, log), dropout (0.1 to 0.4), batch size (1024, 2048, 4096) and weight "
        "decay (0, 1e-5, 1e-4, 1e-3) are tuned: our addition, there is no publication and no published search. "
        "Port of the DrEvalPy 1.7.0 model with the same network and ensemble training. Features are float32 "
        "from the dataset featurizers, ids without a feature row are not scored here but get NaN like every "
        "predictor, and the 10% early-stopping fallback split uses a generator seeded from the seed "
        "hyperparameter."
    ),
)


@register(
    "ensembleMF",
    description="EnsembleMF: ensembled two-tower matrix factorization over expression and fingerprints.",
    reference=_REFERENCE,
    license="MIT",
    accelerator=Accelerator.OPTIONAL,
)
class EnsembleMFPredictor(DevicePicklingMixin, Predictor):
    """Ensemble of two-tower matrix-factorization networks consuming PredictorInput directly."""

    device_modules: ClassVar[tuple[str, ...]] = ("_nets",)
    sample_inputs: ClassVar[Inputs] = Inputs.blocks("gene_expression")
    drug_inputs: ClassVar[Inputs] = Inputs.blocks("fingerprints")
    supports_early_stopping: ClassVar[bool] = True

    fixed_hyperparameters = {
        "hidden_dim": 256,
        "emb_dim": 128,
        "n_layers": 1,
        "use_mlp_head": True,
        "mlp_hidden": 256,
        "use_drug_id_embedding": True,
        "n_ensemble": 20,
        "max_epochs": 300,
        "patience": 25,
        "seed": 0,
    }

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return the fixed architecture and ensemble budget and the four training knobs.

        EnsembleMF has no publication; its defaults are those of DrEvalPy 1.7.0 (a CTRPv2 ablation), so the four
        tuned entries are our addition. The default of each lies inside its range.

        :returns: Search-space specs with a declared default for each parameter.
        """
        return super().get_hyperparameter_space() | {
            "learning_rate": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True, "default": 3e-4},
            "dropout": {"type": "float", "low": 0.1, "high": 0.4, "default": 0.2},
            "batch_size": {"type": "pow2", "low": 10, "high": 12, "default": 2048},
            "weight_decay": {"type": "categorical", "choices": [0.0, 1e-5, 1e-4, 1e-3], "default": 1e-5},
        }

    def __init__(self, hyperparameters: dict[str, Any] | None = None) -> None:
        """Initialize the EnsembleMF predictor.

        :param hyperparameters: Optional hyperparameter overrides.
        """
        super().__init__(hyperparameters)
        self._nets: list[MFNet] = []
        self._drug_ids = np.empty(0, dtype=str)
        self._drug_seen = np.empty(0, dtype=bool)
        self._input_dims = (0, 0)

    def _build_net(self, n_drugs: int) -> MFNet:
        """Construct one ensemble member on the target device.

        :param n_drugs: Number of rows of the drug id-embedding table.
        :returns: Freshly initialized network.
        """
        from .network import MFNet

        hp = self._hyperparameters
        return MFNet(
            self._input_dims[0],
            self._input_dims[1],
            n_drugs,
            hidden_dim=hp["hidden_dim"],
            emb_dim=hp["emb_dim"],
            n_layers=hp["n_layers"],
            dropout=hp["dropout"],
            use_drug_id_embedding=hp["use_drug_id_embedding"],
            use_mlp_head=hp["use_mlp_head"],
            mlp_hidden=hp["mlp_hidden"],
        ).to(self._device)

    def _pairs(self, sample_idx: np.ndarray, drug_idx: np.ndarray, response: np.ndarray) -> PairTensors:
        """Move pair indices and responses to the target device.

        :param sample_idx: Row of each pair's sample in the sorted sample matrix.
        :param drug_idx: Row of each pair's drug in the sorted drug matrix.
        :param response: Response of each pair.
        :returns: The pairs as tensors.
        """
        import torch

        from .training import PairTensors

        return PairTensors(
            torch.as_tensor(sample_idx, dtype=torch.long, device=self._device),
            torch.as_tensor(drug_idx, dtype=torch.long, device=self._device),
            torch.as_tensor(response, dtype=torch.float32, device=self._device),
        )

    def _fit(self, data: PredictorInput) -> None:
        """Train the ensemble members with their own seeds.

        :param data: Training input with gene_expression and fingerprints blocks.
        """
        import torch

        from .data import sorted_entities, split_pairs
        from .training import MemberData, train_member

        hp = self._hyperparameters
        sample_values, sample_idx = data.entity_matrix(Side.SAMPLE, "gene_expression")
        drug_values, drug_idx = data.entity_matrix(Side.DRUG, "fingerprints")
        _, x_sample, sample_pos = sorted_entities(data.sample.entity_ids, sample_values)
        drug_ids, x_drug, drug_pos = sorted_entities(data.drug.entity_ids, drug_values)
        train = self._pairs(sample_pos[sample_idx], drug_pos[drug_idx], data.response)
        validation = None
        stop = data.stopping
        if stop is not None:
            validation = self._pairs(sample_pos[stop.sample_pair_idx], drug_pos[stop.drug_pair_idx], stop.response)
        train, validation = split_pairs(train, validation, hp["seed"])

        self._input_dims = (int(x_sample.shape[1]), int(x_drug.shape[1]))
        self._drug_ids = drug_ids.astype(str)
        self._drug_seen = np.zeros(len(drug_ids), dtype=bool)
        self._drug_seen[train.drug_idx.unique().cpu().numpy()] = True

        member_data = MemberData(
            torch.as_tensor(x_sample, dtype=torch.float32, device=self._device),
            torch.as_tensor(x_drug, dtype=torch.float32, device=self._device),
            train,
            validation,
        )
        seed = hp["seed"]
        on_cpu = self._device.type == "cpu"
        fork: dict[str, Any] = (
            {"devices": []} if on_cpu else {"devices": [self._device], "device_type": self._device.type}
        )
        self._nets = []
        for member in range(hp["n_ensemble"]):
            with torch.random.fork_rng(**fork), fit_scope(f"member{member}"):
                if seed >= 0:
                    torch.manual_seed(seed + member)
                net = self._build_net(len(drug_ids))
                train_member(
                    net,
                    member_data,
                    learning_rate=hp["learning_rate"],
                    weight_decay=hp["weight_decay"],
                    batch_size=hp["batch_size"],
                    max_epochs=hp["max_epochs"],
                    patience=hp["patience"],
                    checkpoint_dir=data.training_context.checkpoint_dir,
                )
            self._nets.append(net)

    def _embedding_rows(self, net: MFNet, drug_ids: np.ndarray) -> torch.Tensor:
        """Gather each drug's trained id-embedding row, with zeros for drugs no training batch contained.

        :param net: Member whose embedding table is read.
        :param drug_ids: Identifiers of the drug rows to encode.
        :returns: ``(len(drug_ids), emb_dim)`` rows.
        """
        import torch

        position = np.searchsorted(self._drug_ids, drug_ids.astype(str)).clip(max=len(self._drug_ids) - 1)
        seen = (self._drug_ids[position] == drug_ids.astype(str)) & self._drug_seen[position]
        rows = torch.zeros(len(drug_ids), net.drug_id_emb.embedding_dim, device=self._device)
        if seen.any():
            rows[torch.as_tensor(seen, device=self._device)] = net.drug_id_emb.weight[
                torch.as_tensor(position[seen], device=self._device)
            ]
        return rows

    def _predict(self, data: PredictorInput) -> np.ndarray:
        """Average the member predictions on the given batch.

        :param data: Featurized pairs to score.
        :returns: One predicted response per pair.
        """
        import torch

        sample_values, sample_pair_idx = data.entity_matrix(Side.SAMPLE, "gene_expression")
        drug_values, drug_pair_idx = data.entity_matrix(Side.DRUG, "fingerprints")
        x_sample = torch.as_tensor(sample_values, dtype=torch.float32, device=self._device)
        x_drug = torch.as_tensor(drug_values, dtype=torch.float32, device=self._device)
        sample_idx = torch.as_tensor(sample_pair_idx, dtype=torch.long, device=self._device)
        drug_idx = torch.as_tensor(drug_pair_idx, dtype=torch.long, device=self._device)
        member_predictions = []
        with torch.no_grad():
            for net in self._nets:
                net.eval()
                rows = self._embedding_rows(net, data.drug.entity_ids) if net.use_drug_id_embedding else None
                z_sample, z_drug = net.encode(x_sample, x_drug, rows)
                member_predictions.append(net.score_pairs(z_sample[sample_idx], z_drug[drug_idx]).cpu().numpy())
        return np.mean(member_predictions, axis=0).astype(np.float64)
