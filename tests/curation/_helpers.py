"""Builders and helpers shared by the curation tests; the fixtures that wrap them are in ``conftest.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drevalpy.curation._curvecurator import FitSpeed
from drevalpy.curation._plan import DEFAULT_MAX_CHUNK_SIZE, combine, fit_chunk, split
from drevalpy.curation._replicate_fits import POOLED


def sigmoid(x: np.ndarray, top: float, bottom: float, ec50: float, slope: float) -> np.ndarray:
    """Evaluate a 4-parameter log-logistic sigmoid."""
    return bottom + (top - bottom) / (1 + (x / ec50) ** slope)


def build_concentration_response_df() -> pd.DataFrame:
    """Artificial concentration-response data: 3 samples x 2 drugs, as a plain function for session-scoped fixtures."""
    concentrations = [0.001, 0.01, 0.1, 1.0, 10.0]
    samples = ["CL_A", "CL_B", "CL_C"]
    drugs = ["DrugX", "DrugY"]

    rng = np.random.default_rng(42)
    rows: list[dict] = []

    for cl in samples:
        for drug in drugs:
            conc_arr = np.array(concentrations)
            if drug == "DrugX":
                intensity = sigmoid(conc_arr, top=1.0, bottom=0.1, ec50=0.5, slope=1.5)
            else:
                intensity = np.ones_like(conc_arr) * 0.95

            noise = rng.normal(0, 0.02, size=len(concentrations))
            intensity = np.clip(intensity + noise, 0.01, 1.5)

            for conc, intens in zip(concentrations, intensity, strict=True):
                rows.append({"drug": drug, "sample": cl, "concentration": conc, "intensity": intens})

    return pd.DataFrame(rows)


def fit_table(viability: pd.DataFrame, *, max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE) -> pd.DataFrame:
    """Split, fit (``fit_speed="fast"``) and combine a viability table as the pooled fit, in this process.

    :param viability: As :func:`drevalpy.curation._plan.split`.
    :param max_chunk_size: Maximum number of curves per chunk.
    :returns: As :func:`drevalpy.curation._plan.combine`.
    """
    chunks = split(viability, POOLED, FitSpeed.FAST, False, max_chunk_size)
    return combine(chunks, {name: fit_chunk(chunk) for name, chunk in chunks.items()}, POOLED)


def build_replicated_wells() -> pd.DataFrame:
    """Wells with a replicate hierarchy, for :func:`curate` with ``replicate_fits=True``.

    * CL_A x DrugX: two experiments (``day1``, ``day2``) of two plates each.
    * CL_B x DrugX: one full plate and one plate with only two concentrations.
    * CL_A x DrugY: a single plate.
    """
    concentrations = np.array([0.001, 0.01, 0.1, 1.0, 10.0])
    dates = {"day1": "2020-01-01", "day2": "2020-01-02"}
    rng = np.random.default_rng(7)
    rows: list[dict] = []

    def plate(sample: str, drug: str, experiment: str, replicate: str, concentrations: np.ndarray, ec50: float) -> None:
        intensity = np.clip(
            sigmoid(concentrations, 1.0, 0.1, ec50, 1.5) + rng.normal(0, 0.02, len(concentrations)), 0.01, 1.5
        )
        for conc, value in zip(concentrations, intensity, strict=True):
            rows.append(
                {
                    "sample": sample,
                    "drug": drug,
                    "concentration": conc,
                    "intensity": value,
                    "experiment": experiment,
                    "replicate": replicate,
                    "plate_date": dates[experiment],
                }
            )

    for experiment, plates in (("day1", ("P1", "P2")), ("day2", ("P3", "P4"))):
        for replicate in plates:
            plate("CL_A", "DrugX", experiment, replicate, concentrations, 0.5)
    plate("CL_B", "DrugX", "day1", "P1", concentrations, 2.0)
    plate("CL_B", "DrugX", "day1", "P5", concentrations[:2], 2.0)
    plate("CL_A", "DrugY", "day1", "P1", concentrations, 0.05)
    return pd.DataFrame(rows)


_CONCENTRATIONS = (0.001, 0.01, 0.1, 1.0, 10.0)


def _viability_rows(samples: list[str], drug: str, scale: float) -> list[dict]:
    """Long-form rows for a sigmoid scaled by a per-sample offset (median normalization removes it)."""
    return [
        {
            "drug": drug,
            "sample": sample,
            "concentration": concentration,
            "intensity": scale * (index + 1) * (0.1 + 0.9 / (1 + (concentration / 0.5) ** 1.5)),
        }
        for index, sample in enumerate(samples)
        for concentration in _CONCENTRATIONS
    ]


def build_normalizable_df() -> pd.DataFrame:
    """Twelve curves across two concentration-range groups, each on its own intensity scale."""
    rows = _viability_rows([f"CL_{index}" for index in range(6)], "DrugX", scale=1.0)
    rows += _viability_rows([f"CL_{index}" for index in range(6)], "DrugY", scale=3.0)
    frame = pd.DataFrame(rows)
    # Push DrugY into a second concentration-range group so the fix is exercised per group.
    frame.loc[frame["drug"] == "DrugY", "concentration"] *= 10.0
    return frame
