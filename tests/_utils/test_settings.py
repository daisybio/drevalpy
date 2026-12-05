"""Tests for :mod:`drevalpy._utils.settings`, the one reader of the ``DREVALPY_*`` variables."""

from __future__ import annotations

import pytest

from drevalpy._utils.settings import Settings


def test_every_variable_is_unset_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("FORCE_CPU", "STRICT_PLUGINS", "CACHE_DIR", "CONFIG_DIR", "ARTIFACTS_URI", "EXTENSIONS_DIR"):
        monkeypatch.delenv(f"DREVALPY_{name}", raising=False)
    monkeypatch.delenv("DREVALPY_ARTIFACTS_STORAGE_OPTIONS", raising=False)

    settings = Settings()

    assert (settings.force_cpu, settings.strict_plugins) == (False, False)
    assert (settings.cache_dir, settings.config_dir, settings.artifacts_uri) == (None, None, None)
    assert (settings.extensions_dir, settings.artifacts_storage_options) == ("", {})


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", "On"])
def test_a_flag_is_on_for_one_true_true_yes_and_on_in_any_case(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("DREVALPY_FORCE_CPU", value)

    assert Settings().force_cpu is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
def test_a_flag_is_off_for_blank_and_the_false_words(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("DREVALPY_FORCE_CPU", value)

    assert Settings().force_cpu is False


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("DREVALPY_FORCE_CPU", "maybe"),
        ("DREVALPY_ARTIFACTS_STORAGE_OPTIONS", "{nope"),
        ("DREVALPY_ARTIFACTS_STORAGE_OPTIONS", '["a", "b"]'),
    ],
    ids=["unknown-flag-word", "invalid-json", "json-but-not-an-object"],
)
def test_a_value_that_does_not_parse_raises_an_error_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValueError, match=variable.removeprefix("DREVALPY_").lower()):
        Settings()
