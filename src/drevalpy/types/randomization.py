"""The randomization test a dataset was made for: one value that says what was randomized and with which seeds."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from drevalpy.types.enums import RandomizationMode, RandomizationType


@dataclass(frozen=True)
class Randomization:
    """One randomization test, complete from the moment its randomized dataset is created.

    :ivar mode: Which views the test ranges over, see :class:`~drevalpy.types.enums.RandomizationMode`.
    :ivar view: The view the test is about: the one that is randomized alone, or the one left out.
    :ivar type: How the featurizer output of the views is randomized.
    :ivar views: The views whose featurizer output is randomized, sorted.
    :ivar root_seed: Root seed of the experiment, from which :attr:`effective_seed` was derived.
    :ivar effective_seed: Seed of the draws of this one test.
    """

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

    def to_json(self) -> str:
        """Return the test as JSON, the form a dataset file stores it in.

        :returns: A JSON object with the six fields.
        """
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> Randomization:
        """Read a test back from :meth:`to_json`.

        :param text: The JSON object.
        :returns: The test.
        """
        fields = json.loads(text)
        return cls(
            **{
                **fields,
                "mode": RandomizationMode(fields["mode"]),
                "type": RandomizationType(fields["type"]),
                "views": tuple(fields["views"]),
            }
        )
