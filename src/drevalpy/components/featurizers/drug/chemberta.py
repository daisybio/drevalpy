"""ChemBERTa drug featurizer with on-the-fly computation fallback."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np

from drevalpy.components.featurizers._dense import PrecomputableFeaturizer, required_smiles
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_source import FeatureSource, Side


class Pooling(StrEnum):
    """How the token embeddings of a SMILES are aggregated into one vector."""

    MEAN = "mean"
    CLS = "cls"
    MAX = "max"


_CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"
_CHEMBERTA_REVISION = "761d6a1"

# Weights are mirrored to the drevalpy artifacts bucket rather than pulled from the
# HuggingFace Hub: Hub downloads are rate-limited per source IP, which fails en masse
# when hundreds of pipeline workers behind one NAT gateway start with a cold cache.
_CHEMBERTA_ARTIFACT = "chemberta_zinc_base_v1_761d6a1"
_CHEMBERTA_ARTIFACT_FILES = (
    "config.json",
    "merges.txt",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
)


@lru_cache(maxsize=1)
def load_chemberta() -> tuple[Any, Any]:
    """Return the cached ChemBERTa tokenizer and model.

    The weights are fetched once from the artifacts location and then reused for
    the lifetime of the process, so repeated HPO trials do not reload them.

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

    try:
        model_dir = str(get_artifact_dir(_CHEMBERTA_ARTIFACT, _CHEMBERTA_ARTIFACT_FILES))
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    except (ImportError, RuntimeError):
        raise
    except Exception as err:
        msg = (
            f"Could not load ChemBERTa weights ({_CHEMBERTA_MODEL} @ {_CHEMBERTA_REVISION}) "
            f"from artifact {_CHEMBERTA_ARTIFACT!r} at {get_artifacts_uri()!r}: {err}. "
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
    """ChemBERTa drug featurizer with on-the-fly fallback."""

    block: ClassVar[str | None] = "chemberta"
    input_views: ClassVar[tuple[str, ...]] = ("chemberta",)
    source_views: ClassVar[tuple[str, ...]] = ("canonical_smiles",)

    def __init__(
        self, *, view: str = "chemberta", pooling: Pooling | str = Pooling.MEAN, max_length: int = 256
    ) -> None:
        """Configure the view and the on-the-fly embedding.

        :param view: Name of the view holding pre-computed embeddings.
        :param pooling: Token aggregation strategy, a :class:`Pooling`.
        :param max_length: Tokenizer truncation length.
        :raises ValueError: If *pooling* is not a :class:`Pooling`.
        """
        super().__init__(view, {"pooling": Pooling(pooling), "max_length": int(max_length)})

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

    def compute(self, source: FeatureSource, ids: np.ndarray) -> np.ndarray:
        """Compute ChemBERTa embeddings from SMILES via pooled hidden states.

        :param source: Drug feature source.
        :param ids: Drug identifiers.
        :returns: Embedding matrix of shape (n_drugs, hidden_dim).
        :raises ValueError: If no SMILES are available.
        """
        smiles = required_smiles(source, ids, f"compute {self._view}")

        import torch

        tokenizer, model = load_chemberta()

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
