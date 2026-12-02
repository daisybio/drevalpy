"""The randomization test of a dataset: its key, its label and its JSON form."""

from __future__ import annotations

import dataclasses

import pytest

from drevalpy.types.enums import RandomizationMode
from tests.synthetic import make_randomization


def test_the_key_names_the_test_and_the_label_is_for_people() -> None:
    test = make_randomization("SVCD", "fingerprints")

    assert test.key == ("SVCD", "fingerprints")
    assert test.label == "SVCD (fingerprints)"
    assert test.mode is RandomizationMode.SVCD


def test_the_json_form_round_trips_every_field() -> None:
    test = make_randomization()

    assert make_randomization().from_json(test.to_json()) == test


def test_a_randomization_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        make_randomization().view = "other"  # type: ignore[misc]
