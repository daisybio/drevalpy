"""One run identity shared by experiment execution and reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from drevalpy.types.data.dataset._dataset import DEFAULT_MEASURE

if TYPE_CHECKING:
    from drevalpy.types.data.dataset import Dataset
    from drevalpy.types.data.fold import Fold


@dataclass(frozen=True)
class RunIdentity:
    """A named model/fold plus all stress-test dimensions and recorded seeds."""

    model_name: str
    dataset_name: str
    split_mode: str
    fold_index: int
    fold_id: str = ""
    randomization: tuple[str, str] | None = None
    robustness_repeat: int | None = None
    provenance: str = "{}"
    #: The response measure the run was trained and scored on.
    measure: str = DEFAULT_MEASURE

    @property
    def fold_key(self) -> tuple[str, str, str, str, str | int]:
        """Identity shared by ordinary and stress-test runs of one fold."""
        return (
            self.dataset_name,
            self.measure,
            self.split_mode,
            "id" if self.fold_id else "index",
            self.fold_id if self.fold_id else self.fold_index,
        )

    @property
    def checkpoint_key(self) -> tuple:
        """Identity of a run without its provenance, so it is known before the run is fitted."""
        return (self.model_name, *self.fold_key, self.randomization, self.robustness_repeat)

    @property
    def run_key(self) -> tuple:
        """Include stress-test settings and seeds without losing ordinary grouping."""
        return (*self.checkpoint_key, self.provenance)

    @classmethod
    def from_metadata(
        cls,
        model_name: str,
        dataset_name: str,
        split_mode: str,
        fold_index: int,
        fold_id: str,
        randomization: tuple[str, str] | None,
        metadata: dict[str, Any],
    ) -> RunIdentity:
        """Build an identity from persisted result or run metadata.

        :param model_name: Named recipe.
        :param dataset_name: Dataset identity.
        :param split_mode: Split protocol.
        :param fold_index: Fold ordinal.
        :param fold_id: Stable fold identifier, when available.
        :param randomization: Optional ``(mode, view)`` stress test.
        :param metadata: Recorded fold and run provenance.
        :returns: Immutable run identity.
        """
        identity = {key: metadata[key] for key in ("randomization_provenance", "execution") if key in metadata}
        return cls(
            model_name,
            dataset_name,
            split_mode,
            fold_index,
            fold_id,
            randomization,
            metadata.get("robustness_repeat"),
            json.dumps(identity, sort_keys=True, separators=(",", ":")),
            metadata.get("measure", DEFAULT_MEASURE),
        )

    @classmethod
    def from_fold(
        cls, model_name: str, dataset: Dataset, fold: Fold, metadata: dict[str, Any] | None = None
    ) -> RunIdentity:
        """Build the identity of *model_name*'s run on *dataset* and *fold*.

        :param model_name: Named recipe.
        :param dataset: Source of the dataset name, the measure and the randomization.
        :param fold: The fold; its split mode must already be canonical (``types`` cannot resolve aliases itself).
        :param metadata: Metadata to read the fold fields and the provenance from, such as the run metadata of a
            fit; ``None`` reads the fold's own metadata, which has no provenance.
        :returns: Immutable run identity.
        """
        metadata = fold.metadata if metadata is None else metadata
        return cls.from_metadata(
            model_name,
            dataset.name,
            metadata.get("split_mode", ""),
            metadata.get("fold_index", 0),
            metadata.get("fold_id", ""),
            dataset.randomization,
            {**metadata, "measure": dataset.measure},
        )
