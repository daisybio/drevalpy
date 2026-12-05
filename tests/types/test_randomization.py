"""The randomization test of a dataset: its key, its label and its JSON form."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from drevalpy.types.enums import RandomizationMode
from drevalpy.types.randomization import Randomization
from tests.synthetic import make_randomization


def test_the_key_names_the_test_and_the_label_is_for_people() -> None:
    test = make_randomization("SVCD", "fingerprints")

    assert test.key == ("SVCD", "fingerprints")
    assert test.label == "SVCD (fingerprints)"
    assert test.mode is RandomizationMode.SVCD


def test_the_json_form_round_trips_every_field() -> None:
    test = make_randomization()

    assert Randomization.model_validate_json(test.model_dump_json()) == test


def test_the_json_form_is_one_compact_object_of_the_six_fields() -> None:
    fields = json.loads(make_randomization("SVCD", "fingerprints").model_dump_json())

    assert list(fields) == ["mode", "view", "type", "views", "root_seed", "effective_seed"]
    assert fields["mode"] == "SVCD"
    assert isinstance(fields["views"], list)
    assert " " not in make_randomization().model_dump_json()


def test_a_randomization_is_frozen() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        make_randomization().view = "other"  # type: ignore[misc]
