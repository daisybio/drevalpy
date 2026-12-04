"""ChemBERTa drug featurizer with on-the-fly computation fallback.

:class:`ChemBertaCheckpoint` names the pre-trained weights by their Hugging Face Hub model ID.
Each is pinned to one Hub commit in ``_REVISIONS``, and its files are mirrored as the artifact
named after the model and that commit (see ``_artifact``). A new checkpoint is an enum member,
a pinned revision and the upload of its files under that artifact name.

The checkpoint is a setting of the featurizer, so a view precomputed with one checkpoint is never
read by a featurizer with another. The ``chemberta`` view a dataset ships records no settings; it
holds embeddings of :attr:`ChemBertaCheckpoint.ZINC_BASE_V1`, so only that checkpoint reads it.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from functools import lru_cache
from typing import Any, ClassVar, Final

import numpy as np

from drevalpy.components.featurizers._dense import PrecomputableFeaturizer, required_smiles
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side


class Pooling(StrEnum):
    """How the token embeddings of a SMILES are aggregated into one vector."""

    MEAN = "mean"
    CLS = "cls"
    MAX = "max"


class ChemBertaCheckpoint(StrEnum):
    """Pre-trained ChemBERTa weights, by Hugging Face Hub model ID."""

    #: RoBERTa trained on 100k SMILES from ZINC; the default, and the one shipped views hold.
    ZINC_BASE_V1 = "seyonec/ChemBERTa-zinc-base-v1"
    #: RoBERTa trained on 10M SMILES from PubChem with a byte-pair tokenizer of 450k merges.
    PUBCHEM10M_BPE_450K = "seyonec/PubChem10M_SMILES_BPE_450k"


#: The Hub commit each checkpoint is pinned to.
_REVISIONS: Final[Mapping[ChemBertaCheckpoint, str]] = {
    ChemBertaCheckpoint.ZINC_BASE_V1: "761d6a1",
    ChemBertaCheckpoint.PUBCHEM10M_BPE_450K: "c18fccd",
}

# Weights are mirrored to the drevalpy artifacts bucket rather than pulled from the
# HuggingFace Hub: Hub downloads are rate-limited per source IP, which fails en masse
# when hundreds of pipeline workers behind one NAT gateway start with a cold cache.
_CHEMBERTA_ARTIFACT_FILES = (
    "config.json",
    "merges.txt",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _artifact(checkpoint: ChemBertaCheckpoint) -> str:
    """Return the name of the artifact directory mirroring *checkpoint* at its pinned revision.

    :param checkpoint: The checkpoint.
    :returns: The Hub model name in snake case, then the revision, such as ``chemberta_zinc_base_v1_761d6a1``.
    """
    model = checkpoint.value.rsplit("/", 1)[-1].lower().replace("-", "_")
    return f"{model}_{_REVISIONS[checkpoint]}"


@lru_cache(maxsize=len(ChemBertaCheckpoint))
def load_chemberta(checkpoint: ChemBertaCheckpoint) -> tuple[Any, Any]:
    """Return the cached tokenizer and model of a ChemBERTa checkpoint.

    The weights are fetched once from the artifacts location and then reused for
    the lifetime of the process, so repeated HPO trials do not reload them.

    :param checkpoint: The weights to load.
    :returns: Tuple of (tokenizer, model) with the model in eval mode.
    :raises ImportError: If transformers or torch are unavailable.
    :raises RuntimeError: If the weights cannot be fetched or loaded.
    """
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as err:
        msg = "transformers and torch are required for on-the-fly ChemBERTa computation: pip install transformers torch"
        raise ImportError(msg) from err

    from drevalpy.data.artifacts import get_artifact_dir, get_artifacts_uri

    artifact = _artifact(checkpoint)
    try:
        model_dir = str(get_artifact_dir(artifact, _CHEMBERTA_ARTIFACT_FILES))
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    except (ImportError, RuntimeError):
        raise
    except Exception as err:
        msg = (
            f"Could not load ChemBERTa weights ({checkpoint.value} @ {_REVISIONS[checkpoint]}) "
            f"from artifact {artifact!r} at {get_artifacts_uri()!r}: {err}. "
            "Check credentials and connectivity for that location, or point "
            "DREVALPY_ARTIFACTS_URI at a reachable mirror."
        )
        raise RuntimeError(msg) from err

    model.eval()
    return tokenizer, model


@register(
    "chemberta",
    side=Side.DRUG,
    description="ChemBERTa embeddings loaded from pre-computed view or computed on the fly via transformers.",
    artifact_license="MIT",
)
class ChemBertaFeaturizer(PrecomputableFeaturizer):
    """ChemBERTa drug featurizer with on-the-fly fallback.

    The embedding of a SMILES pools the last hidden state of the ``checkpoint`` over its tokens.
    A preset picks the checkpoint by its Hub model ID under ``options``:

    .. code-block:: yaml

       drug_featurizer:
         name: chemberta
         options:
           checkpoint: seyonec/PubChem10M_SMILES_BPE_450k
    """

    block: ClassVar[str | None] = "chemberta"
    input_views: ClassVar[tuple[str, ...]] = ("chemberta",)
    source_views: ClassVar[tuple[str, ...]] = ("canonical_smiles",)

    def __init__(
        self,
        *,
        view: str = "chemberta",
        checkpoint: ChemBertaCheckpoint | str = ChemBertaCheckpoint.ZINC_BASE_V1,
        pooling: Pooling | str = Pooling.MEAN,
        max_length: int = 256,
    ) -> None:
        """Configure the view and the on-the-fly embedding.

        :param view: Name of the view holding pre-computed embeddings.
        :param checkpoint: Pre-trained weights, a :class:`ChemBertaCheckpoint` or its Hub model ID; any
            other value raises ``ValueError``. Fixed by a preset under ``options``, not tuned.
        :param pooling: Token aggregation strategy, a :class:`Pooling`; any other value raises ``ValueError``.
        :param max_length: Tokenizer truncation length.
        """
        super().__init__(
            view,
            {
                "checkpoint": ChemBertaCheckpoint(checkpoint),
                "pooling": Pooling(pooling),
                "max_length": int(max_length),
            },
        )

    @classmethod
    def get_hyperparameter_space(cls) -> dict[str, dict[str, Any]]:
        """Return tunable hyperparameter specs.

        :returns: HP space mapping.
        """
        return {
            "pooling": {
                "type": "categorical",
                "choices": [item.value for item in Pooling],
                "default": Pooling.MEAN.value,
            },
            "max_length": {"type": "categorical", "choices": [64, 128, 256], "default": 256},
        }

    def reads_view(self, source: FeatureSource) -> bool:
        """Return whether *source* holds the view computed with this featurizer's settings.

        A view without recorded settings, as datasets ship it, holds embeddings of
        :attr:`ChemBertaCheckpoint.ZINC_BASE_V1`, so a featurizer with another checkpoint computes instead.

        :param source: Drug feature source.
        :returns: ``True`` to read the view, ``False`` to compute.
        """
        if (
            self._settings["checkpoint"] != ChemBertaCheckpoint.ZINC_BASE_V1
            and source.view_settings(self._view) is None
        ):
            return False
        return super().reads_view(source)

    def compute(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Compute ChemBERTa embeddings from SMILES via pooled hidden states.

        A source without SMILES raises ``ValueError``.

        :param source: Drug feature source.
        :param ids: Drug identifiers.
        :returns: Embedding matrix of shape (n_drugs, hidden_dim).
        """
        smiles = required_smiles(source, ids, f"compute {self._view}")

        import torch

        tokenizer, model = load_chemberta(self._settings["checkpoint"])

        embeddings = []
        for smi in smiles:
            if smi and isinstance(smi, str):
                inputs = tokenizer(smi, return_tensors="pt", truncation=True, max_length=self._settings["max_length"])
                with torch.no_grad():
                    outputs = model(**inputs)
                    hidden_states = outputs.last_hidden_state
                embedding = self._pool(hidden_states)
            else:
                embedding = np.full(model.config.hidden_size, np.nan, dtype=np.float32)
            embeddings.append(embedding)

        if not embeddings:
            return np.empty((0, model.config.hidden_size), dtype=np.float32)
        return np.vstack(embeddings).astype(np.float32)

    def _pool(self, hidden_states: Any) -> np.ndarray:
        """Apply pooling strategy to hidden states.

        :param hidden_states: Tensor of shape (1, seq_len, hidden_dim).
        :returns: Pooled embedding vector.
        """
        pooling = self._settings["pooling"]
        if pooling == Pooling.CLS:
            return hidden_states[:, 0, :].squeeze(0).numpy()
        if pooling == Pooling.MAX:
            return hidden_states.max(dim=1).values.squeeze(0).numpy()
        return hidden_states.mean(dim=1).squeeze(0).numpy()
