"""Random seed setup for experiment runs."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from drevalpy.types.results._identity import RunIdentity


def seed_everything(seed: int = 42) -> None:
    """Seed python ``random``, numpy, and torch (CPU + CUDA).

    :param seed: Random seed applied to all supported RNG backends.

    ``PYTHONHASHSEED`` is deliberately not touched: it is read once at interpreter
    start-up, so setting it afterwards would not change string hashing.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_rng(seed: int) -> Iterator[None]:
    """Seed every RNG backend for the body and restore the global RNG state afterwards.

    The state of python ``random``, numpy and torch (CPU, and CUDA when available) is saved, set by
    :func:`seed_everything` and restored on exit, also when the body raises. So a computation that
    draws random numbers gives the same result wherever it runs, and leaves the caller's stream untouched.

    :param seed: Random seed applied to all supported RNG backends inside the body.
    :yields: Nothing; the body runs with the seeded RNGs.
    """
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    seed_everything(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def digest32(parts: list) -> int:
    """Hash JSON-serialisable *parts* to a 32-bit unsigned integer, stable across processes and platforms.

    :param parts: Values that identify what is seeded.
    :returns: The first four bytes of the SHA-256 of their compact JSON, big-endian.
    """
    key = json.dumps(parts, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def fit_seed(root_seed: int, identity: RunIdentity) -> int:
    """Derive the stable RNG seed of one fit from a root seed and its run identity.

    The seed depends only on the model, dataset, split mode, fold, randomization test and robustness repeat. The
    seeds of the randomization test are not part of it.

    :param root_seed: User-facing seed of the experiment.
    :param identity: Identity of the run about to be fitted.
    :returns: Deterministic 32-bit unsigned integer, usable with every RNG backend.
    """
    return digest32(
        [
            root_seed,
            identity.model_name,
            identity.dataset_name,
            identity.split_mode,
            identity.fold_index,
            identity.fold_id,
            identity.randomization_key,
            identity.robustness_repeat,
        ]
    )


def keyed_seed(root_seed: int, key: str) -> int:
    """Derive the RNG seed of one keyed part of a run from a root seed and the part's key.

    A single-drug predictor fits one model per drug, keyed by the drug id, and a randomized
    featurizer draws the values of each entity, keyed by the entity id, and the permutation of each
    group of views, keyed by their names. Seeding each part from its key, rather than letting the parts
    share one RNG stream, makes a part independent of which other parts there are and of the order or
    process they are drawn in.

    :param root_seed: Seed of the whole, such as the seed drawn once per fit from the already seeded
        global RNG.
    :param key: Identifier of the part, such as a drug id.
    :returns: Deterministic 32-bit unsigned integer, usable with every RNG backend.
    """
    return digest32([root_seed, key])
