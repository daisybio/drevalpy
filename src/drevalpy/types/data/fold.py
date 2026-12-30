"""A cross-validation fold: the pair masks to train, validate and test on."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from upath import UPath as Path

from drevalpy.errors import InvalidInputError

from .selection_mask import SelectionMask


@dataclass(frozen=True, slots=True)
class Fold:
    """One cross-validation fold: the pairs to train on, to validate on and to test on.

    In every split mode, each mask is a ``SelectionMask`` with shape (n_samples, n_drugs).

    The other fields record where the fold comes from. ``drevalpy.split`` fills them in, and a fold built by
    hand leaves them unset; :attr:`digest` identifies the masks.

    :ivar split_mode: The registered split mode the fold was made under; empty when unset.
    :ivar fold_index: Position of the fold in the list of its split.
    :ivar n_splits: The number of folds of the split, one per study for study holdouts.
    :ivar validation_ratio: The ``validation_ratio`` the split was made with.
    :ivar random_state: The ``seed`` of the split; every registered splitter records it. A model with early
        stopping draws its holdout from it, unless the validation mask carries a ``pair_seed``, so a
        hand-built fold for such a model sets one of the two.
    :ivar measure: The response measure the split was made on. A run on the fold trains and scores on it.
    :ivar quality: The curve-quality rule of the split, as ``CurveQuality.to_metadata()`` writes it.
    :ivar test_study: The held-out study for a study split.
    :ivar study_digest: Checksum of the study, ordered IDs, usable pairs and masks for ``LStOSeen``.
    :ivar target_pairs: Usable responses in the held-out study before ``LStOSeen`` restricts the test mask.
    :ivar robustness_repeat: The index of the robustness variant, or ``None`` for an ordinary fold.
    :ivar labels: What the splitter records about the fold beyond these fields, such as its position in a grid of
        training-set sizes: names mapped to strings, integers, floats or booleans. drevalpy keeps them through
        ``split``, robustness variants and ``save``/``load``, and reads none of them.
    """

    train: SelectionMask
    test: SelectionMask
    val: SelectionMask
    stopping: SelectionMask | None = None
    split_mode: str = ""
    fold_index: int = 0
    n_splits: int | None = None
    validation_ratio: float | None = None
    random_state: int | None = None
    measure: str | None = None
    quality: dict[str, Any] | None = field(default=None, hash=False)
    test_study: str | None = None
    robustness_repeat: int | None = None
    labels: dict[str, str | int | float | bool] = field(default_factory=dict, hash=False)
    study_digest: str | None = None
    target_pairs: int | None = None

    def __post_init__(self) -> None:
        """Check that every label is a string name with a value ``save`` can write as JSON.

        :raises InvalidInputError: If a label name is not a string, or its value is not a string, integer, float or
            boolean.
        """
        for name, value in self.labels.items():
            if not isinstance(name, str) or not isinstance(value, str | int | float | bool):
                raise InvalidInputError(
                    f"Fold label {name!r} = {value!r}: a label maps a string name to a string, integer, float or "
                    "boolean"
                )

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the response matrix (n_samples, n_drugs)."""
        return self.train.shape

    @property
    def train_val(self) -> SelectionMask:
        """Merged train | val mask for final retraining (excludes stopping if set)."""
        return self.train | self.val

    @property
    def filename(self) -> str:
        """Name of the file ``drevalpy split`` and ``drevalpy robustness`` write the fold to.

        ``fold_<fold_index>.npz``, and ``fold_<fold_index>_repeat_<robustness_repeat>.npz`` for a robustness variant.
        """
        repeat = "" if self.robustness_repeat is None else f"_repeat_{self.robustness_repeat}"
        return f"fold_{self.fold_index}{repeat}.npz"

    @property
    def digest(self) -> str:
        """Deterministic 12-character SHA-256 hex digest of the train, test, and full val masks."""
        full_val = self.val if self.stopping is None else (self.val | self.stopping)
        hasher = hashlib.sha256()
        hasher.update(self.train.mask.tobytes())
        hasher.update(self.test.mask.tobytes())
        hasher.update(full_val.mask.tobytes())
        return hasher.hexdigest()[:12]

    def save(self, path: str | Path) -> None:
        """Save to a .npz file (compressed bool arrays, the pair-order seeds and the JSON-encoded record fields).

        :param path: Output file path (should end in .npz).
        """
        pair_seeds: dict[str, int | None] = {name: getattr(self, name).pair_seed for name in ("train", "test", "val")}
        arrays: dict[str, np.ndarray] = {
            "train": self.train.mask,
            "test": self.test.mask,
            "val": self.val.mask,
        }
        if self.stopping is not None:
            arrays["stopping"] = self.stopping.mask
            pair_seeds["stopping"] = self.stopping.pair_seed
        arrays["pair_seeds"] = np.array(json.dumps(pair_seeds))
        record = {name: getattr(self, name) for name in _RECORD_FIELDS}
        if self.study_digest is None:
            del record["study_digest"]
        if self.target_pairs is None:
            del record["target_pairs"]
        arrays["_metadata"] = np.array(json.dumps(record))
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("wb") as file:
            np.savez_compressed(file, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Fold:
        """Load from a .npz file.

        :param path: Path to a .npz file saved by ``save()``.
        :returns: Reconstructed Fold, with the record fields it was saved with.
        """
        with Path(path).open("rb") as file, np.load(file, allow_pickle=False) as data:
            record = json.loads(str(data["_metadata"]))
            seeds = json.loads(str(data["pair_seeds"]))
            stopping = SelectionMask(data["stopping"], seeds.get("stopping")) if "stopping" in data else None
            return cls(
                train=SelectionMask(data["train"], seeds.get("train")),
                test=SelectionMask(data["test"], seeds.get("test")),
                val=SelectionMask(data["val"], seeds.get("val")),
                stopping=stopping,
                **record,
            )

    def __repr__(self) -> str:
        """Return a formatted summary."""
        lines = [
            "Fold",
            f"    Shape: {self.shape}",
            f"    Train: {len(self.train)} pairs",
            f"    Test: {len(self.test)} pairs",
            f"    Val: {len(self.val)} pairs",
        ]
        if self.stopping is not None:
            lines.append(f"    Stopping: {len(self.stopping)} pairs")
        for name in _RECORD_FIELDS:
            value = getattr(self, name)
            if value not in ("", None, {}):
                lines.append(f"    {name}: {value}")
        return "\n".join(lines)


#: The fields that record where the fold comes from, which the saved file holds as JSON.
_RECORD_FIELDS = tuple(f.name for f in fields(Fold) if f.name not in ("train", "test", "val", "stopping"))
