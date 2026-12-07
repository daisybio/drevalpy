"""Run-scoped cache of fitted featurizers, shared by drugs, tuning trials and worker processes.

Per-drug tuning builds one :class:`~drevalpy.models.drp_model.DRPModel` per drug and per trial, and each fits its
featurizers on the same fold-wide entities. A featurizer fit that depends only on its hyperparameter values and those
entities is therefore the same fit every time; this module does it once and reuses it.

- **Lifetime.** One run. The cache directory belongs to the run and is never shared with another, so the config,
  the dataset and the randomization are constant and are not part of the key.
- **Key.** The SHA-256 of the :func:`featurizer_config_key` (the slot and the model's qualified hyperparameter values
  of that slot) and of the entity arrays ``train``, ``train_pairs`` and ``es_pairs`` of the
  :class:`~drevalpy.components.featurizers.featurizer.FitEntities`. Entity IDs are serialised as JSON values, never as
  the bytes of an object-dtype array, which hold pointers.
- **Lock.** One :class:`filelock.FileLock` per key; the whole check, fit and write runs under it, so concurrent loky
  workers that need the same entry wait for the first fit and then load it.
- **Write.** The fitted featurizer is dumped under a temporary name and moved into place with ``os.replace``, so a
  reader never sees a partial file.
- **Determinism.** A miss seeds every RNG from the run seed and the key before it fits, so the fitted featurizer does
  not depend on the RNG state it finds or on which drug fits first. A miss leaves the global RNGs elsewhere than a hit
  does, so whatever draws random numbers after it is seeded again by the caller:
  :func:`~drevalpy.models.drp_model.fit_drug_model` seeds the predictor fit. Results do not depend on ``n_jobs``.

``filelock`` and ``joblib`` are imported inside the functions that use them (import-cost policy).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from upath import UPath

from drevalpy._utils.seed import keyed_seed, seed_everything

if TYPE_CHECKING:
    from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
    from drevalpy.types.data.feature_source import FeatureSource


def featurizer_config_key(slot: str, values: Mapping[str, Any]) -> str:
    """Build the stable string that identifies the hyperparameter values of one featurizer slot.

    :param slot: Name of the featurizer slot, such as ``sample_featurizer``.
    :param values: Qualified hyperparameter values of the model; those under ``f"{slot}."`` are kept.
    :returns: Compact JSON with sorted keys of the slot and its values.
    """
    prefix = f"{slot}."
    own = {key: value for key, value in values.items() if key.startswith(prefix)}
    return json.dumps([slot, own], sort_keys=True, separators=(",", ":"), default=list)


def _entity_payload(ids: np.ndarray | None) -> list[Any] | None:
    """Return the JSON-serialisable values of an entity array, ``None`` for an absent one."""
    return None if ids is None else np.asarray(ids).tolist()


@dataclass(frozen=True)
class FeaturizerFitCache:
    """Directory of fitted featurizers of one run, safe to share between processes.

    :param directory: Directory that holds the ``<key>.joblib`` entries and ``<key>.lock`` files.
    :param seed: Run seed from which the seed of each fit is derived.
    """

    directory: UPath
    seed: int

    def fit(self, featurizer: Featurizer, source: FeatureSource, entities: FitEntities, config_key: str) -> Featurizer:
        """Return *featurizer* fitted on *entities*, from the cache when an identical fit exists.

        A hit and a miss return equivalent featurizers, so the fit does not depend on ``n_jobs`` or on which drug fits
        first. On a hit the featurizer passed in is not fitted and the loaded one is returned. A miss reseeds every
        RNG; a hit leaves them as they are.

        :param featurizer: Unfitted featurizer with the hyperparameter values of *config_key*.
        :param source: Feature source of the featurizer's side.
        :param entities: Usable entity IDs to fit on.
        :param config_key: Output of :func:`featurizer_config_key` for the featurizer's slot.
        :returns: The fitted featurizer.
        """
        import joblib
        from filelock import FileLock

        key = hashlib.sha256(
            json.dumps(
                [
                    config_key,
                    _entity_payload(entities.train),
                    _entity_payload(entities.train_pairs),
                    _entity_payload(entities.es_pairs),
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{key}.joblib"
        with FileLock(str(directory / f"{key}.lock")):
            if path.exists():
                with path.open("rb") as handle:
                    return joblib.load(handle)
            seed_everything(keyed_seed(self.seed, key))
            fitted = featurizer.fit(source, entities)
            temporary = directory / f"{key}.{os.getpid()}.tmp"
            with temporary.open("wb") as handle:
                joblib.dump(fitted, handle)
            os.replace(str(temporary), str(path))
            return fitted
