"""One run identity shared by experiment execution and reports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from drevalpy.types.data.dataset._dataset import DEFAULT_MEASURE
from drevalpy.types.randomization import Randomization

if TYPE_CHECKING:
    from drevalpy.types.data.dataset import Dataset
    from drevalpy.types.data.fold import Fold


class RunIdentity(BaseModel):
    """A named model/fold plus all stress-test dimensions."""

    # ``model_name`` is a field: pydantic before 2.10 reserves the ``model_`` prefix.
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_name: str
    dataset_name: str
    split_mode: str
    fold_index: int
    fold_id: str = ""
    randomization: Randomization | None = None
    robustness_repeat: int | None = None
    #: The response measure the run was trained and scored on.
    measure: str = DEFAULT_MEASURE
    #: The study the fold tests on; ``LStO`` only.
    test_study: str | None = None

    @property
    def randomization_key(self) -> tuple[str, str] | None:
        """The ``(mode, view)`` of the randomization test, or ``None`` for unrandomized data."""
        return None if self.randomization is None else self.randomization.key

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
        """Identity of a run, known before the run is fitted: its fold, model, randomization and robustness repeat."""
        return (self.model_name, *self.fold_key, self.randomization_key, self.robustness_repeat)

    @classmethod
    def from_fold(cls, model_name: str, dataset: Dataset, fold: Fold) -> RunIdentity:
        """Build the identity of *model_name*'s run on *dataset* and *fold*.

        :param model_name: Named recipe.
        :param dataset: Source of the dataset name, the measure and the randomization.
        :param fold: The fold, which names the split mode, the fold and the robustness repeat.
        :returns: Immutable run identity.
        """
        return cls(
            model_name=model_name,
            dataset_name=dataset.name,
            split_mode=fold.split_mode,
            fold_index=fold.fold_index,
            fold_id=fold.digest,
            randomization=dataset.randomization,
            robustness_repeat=fold.robustness_repeat,
            measure=dataset.measure,
            test_study=fold.test_study,
        )
