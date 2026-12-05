"""The randomization test a dataset was made for: one value that says what was randomized and with which seeds."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from drevalpy.types.enums import RandomizationMode, RandomizationType


class Randomization(BaseModel):
    """One randomization test, complete from the moment its randomized dataset is created.

    :ivar mode: Which views the test ranges over, see :class:`~drevalpy.types.enums.RandomizationMode`.
    :ivar view: The view the test is about: the one that is randomized alone, or the one left out.
    :ivar type: How the featurizer output of the views is randomized.
    :ivar views: The views whose featurizer output is randomized, sorted.
    :ivar root_seed: Root seed of the experiment, from which :attr:`effective_seed` was derived.
    :ivar effective_seed: Seed of the draws of this one test.
    """

    model_config = ConfigDict(frozen=True)

    mode: RandomizationMode
    view: str
    type: RandomizationType
    views: tuple[str, ...]
    root_seed: int
    effective_seed: int

    @property
    def key(self) -> tuple[str, str]:
        """The ``(mode, view)`` pair that names the test in file names, run keys and run selection."""
        return (self.mode.value, self.view)

    @property
    def label(self) -> str:
        """The test as logs, reports and tables name it: ``"<mode> (<view>)"``."""
        return f"{self.mode.value} ({self.view})"
