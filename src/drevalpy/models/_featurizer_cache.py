"""Run-scoped cache of fitted featurizers, shared by drugs, tuning trials and worker processes.

Per-drug tuning builds one :class:`~drevalpy.models.drp_model.DRPModel` per drug and per trial, and each fits its
featurizers on the same fold-wide entities. A featurizer fit that depends only on its hyperparameter values and those
entities is therefore the same fit every time; this module does it once and reuses it.

- **Lifetime.** One run: the per-drug tuning of one fold, or the final fit of one per-drug tuned model. The cache
  directory belongs to the run and is never shared with another, so the config, the dataset, the randomization and
  the entities the featurizers fit on (the usable entities of the run's whole training and early-stopping scopes)
  are constant and are not part of the key.
- **Key.** The SHA-256 of the :func:`featurizer_config_key`: the slot and the model's qualified hyperparameter values
  of that slot.
- **Lock.** One :class:`filelock.FileLock` per key, taken on a miss only: the check, fit and write run under it, so
  concurrent loky workers that need the same entry wait for the first fit and then load it. A hit reads without it.
- **Write.** The fitted featurizer is dumped under a temporary name and moved into place with ``os.replace``, so a
  reader never sees a partial file, and an entry that exists is complete.
- **Memory.** Each process keeps the fits it has loaded or made, so it reads an entry at most once: a drug model of
  each drug and of each trial gets the same fitted featurizer object, which it only reads. It also keeps the usable
  pairs of the whole scope that the featurizers of each configuration fit on (:meth:`FeaturizerFitCache.fit_pairs`),
  which every drug model of the run would otherwise select again, reading each featurizer's view for every sample.
  The memory is not pickled, so a worker starts with its own.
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from upath import UPath

from drevalpy._utils.seed import keyed_seed, seed_everything

if TYPE_CHECKING:
    from drevalpy.components.featurizers.featurizer import Featurizer, FitEntities
    from drevalpy.types.data.feature_source import FeatureSource

_Pairs = TypeVar("_Pairs")


def featurizer_config_key(slot: str, values: Mapping[str, Any]) -> str:
    """Build the stable string that identifies the hyperparameter values of one featurizer slot.

    :param slot: Name of the featurizer slot, such as ``sample_featurizer``.
    :param values: Qualified hyperparameter values of the model; those under ``f"{slot}."`` are kept.
    :returns: Compact JSON with sorted keys of the slot and its values.
    """
    prefix = f"{slot}."
    own = {key: value for key, value in values.items() if key.startswith(prefix)}
    return json.dumps([slot, own], sort_keys=True, separators=(",", ":"), default=list)


@dataclass(frozen=True)
class FeaturizerFitCache:
    """Directory of fitted featurizers of one run, safe to share between processes.

    :param directory: Directory that holds the ``<key>.joblib`` entries and ``<key>.lock`` files.
    :param seed: Run seed from which the seed of each fit is derived.
    """

    directory: UPath
    seed: int
    _loaded: dict[str, Featurizer] = field(default_factory=dict, init=False, repr=False, compare=False)
    _fit_pairs: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the directory and seed, without the fits this process holds."""
        return {"directory": self.directory, "seed": self.seed}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the directory and seed, with an empty memory of loaded fits and pairs."""
        for name, value in {**state, "_loaded": {}, "_fit_pairs": {}}.items():
            object.__setattr__(self, name, value)

    def fit(self, featurizer: Featurizer, source: FeatureSource, entities: FitEntities, config_key: str) -> Featurizer:
        """Return *featurizer* fitted on *entities*, from the cache when it holds the fit of *config_key*.

        A hit and a miss return equivalent featurizers, so the fit does not depend on ``n_jobs`` or on which drug fits
        first. On a hit the featurizer passed in is not fitted and the loaded one is returned. A miss reseeds every
        RNG; a hit leaves them as they are.

        :param featurizer: Unfitted featurizer with the hyperparameter values of *config_key*.
        :param source: Feature source of the featurizer's side.
        :param entities: Usable entity IDs to fit on, the same for every call of the run.
        :param config_key: Output of :func:`featurizer_config_key` for the featurizer's slot.
        :returns: The fitted featurizer.
        """
        import joblib
        from filelock import FileLock

        key = _entry_key(config_key)
        if key in self._loaded:
            return self._loaded[key]
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{key}.joblib"
        if not path.exists():
            with FileLock(str(directory / f"{key}.lock")):
                if not path.exists():
                    seed_everything(keyed_seed(self.seed, key))
                    fitted = featurizer.fit(source, entities)
                    temporary = directory / f"{key}.{os.getpid()}.tmp"
                    with temporary.open("wb") as handle:
                        joblib.dump(fitted, handle)
                    os.replace(str(temporary), str(path))
                    self._loaded[key] = fitted
                    return fitted
        return self.load(config_key)

    def fit_pairs(self, config_key: str, select: Callable[[], _Pairs]) -> _Pairs:
        """Return the usable pairs of the whole scope that the featurizers of *config_key* fit on, selected once.

        :param config_key: The :func:`featurizer_config_key` of every featurizer slot of the model, joined.
        :param select: Selects the pairs; called on the first request of *config_key* in this process.
        :returns: The pairs, the one object this process holds for the key.
        """
        if config_key not in self._fit_pairs:
            self._fit_pairs[config_key] = select()
        return self._fit_pairs[config_key]

    def load(self, config_key: str) -> Featurizer:
        """Return the fit of *config_key* that a call of :meth:`fit` in any process of the run made.

        :param config_key: Output of :func:`featurizer_config_key` for the featurizer's slot.
        :returns: The fitted featurizer, the one object this process holds for the key.
        """
        import joblib

        key = _entry_key(config_key)
        if key not in self._loaded:
            with (self.directory / f"{key}.joblib").open("rb") as handle:
                self._loaded[key] = joblib.load(handle)
        return self._loaded[key]


def _entry_key(config_key: str) -> str:
    """Return the file name stem of the entry of *config_key*."""
    return hashlib.sha256(config_key.encode()).hexdigest()
