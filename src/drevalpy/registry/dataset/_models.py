"""Pydantic models for drevalpy user configuration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SourceEntry(BaseModel):
    """A dataset source with a base URL and optional fsspec storage options."""

    url: str
    storage_options: dict[str, Any] = Field(default_factory=dict)


class DatasetEntry(BaseModel):
    """A registered dataset pointing to a source and filename, with an optional SHA-256 of the file."""

    source: str
    file: str
    sha256: str | None = None


class DrevalConfig(BaseModel):
    """Dataset registry config file schema.

    The file contains only sources and datasets at the root level.
    """

    model_config = {"extra": "forbid"}

    sources: dict[str, SourceEntry] = Field(default_factory=dict)
    datasets: dict[str, DatasetEntry] = Field(default_factory=dict)
