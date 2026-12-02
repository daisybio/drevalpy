"""The in-memory feature source the featurizer tests read from, on either side."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from drevalpy.types.data.feature_source import FeatureSource, Side
from drevalpy.types.data.views import DRUG_GRAPH_VIEW, SMILES_COLUMN


class MockFeatureSource(FeatureSource):
    """In-memory feature source: per-entity view values, feature names, ``uns`` metadata, SMILES and view settings."""

    def __init__(
        self,
        features: Mapping[str, Mapping[str, Any]],
        meta_info: Mapping[str, Any] | None = None,
        *,
        side: Side = Side.SAMPLE,
        smiles: Mapping[str, Any] | None = None,
        settings: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Serve *features* for the entities of *side*.

        :param features: Mapping of entity_id -> {view_name -> feature_array}; ``"tissue"`` holds the label.
        :param meta_info: Optional mapping of view_name -> feature names, or of ``uns`` key -> value.
        :param side: Entity side the source serves.
        :param smiles: Mapping of drug id -> SMILES; without it the source has no SMILES column.
        :param settings: Mapping of view_name -> the settings the view was computed with.
        """
        self.side = side
        self._features = {entity: dict(views) for entity, views in features.items()}
        self._meta_info = dict(meta_info or {})
        self._smiles = None if smiles is None else dict(smiles)
        self._settings = {view: dict(values) for view, values in (settings or {}).items()}

    @property
    def identifiers(self) -> np.ndarray:
        """Every entity the mock serves: those with features, then those with only a SMILES."""
        return np.array(list(dict.fromkeys([*self._features, *(self._smiles or {})])), dtype=str)

    @property
    def features(self) -> dict[str, dict[str, Any]]:
        """Direct access to the backing features dict."""
        return self._features

    def __contains__(self, name: str) -> bool:
        """Report the views that have feature names or values, and the SMILES column when there are SMILES."""
        if name == SMILES_COLUMN:
            return self._smiles is not None
        return self.feature_names(name) is not None or any(name in views for views in self._features.values())

    def view(self, name: str, ids: np.ndarray) -> np.ndarray:
        """Return (len(ids), n_features) float array for a dense view; no ids give zero rows.

        On the drug side, a view of per-drug matrices (MolGNet node features) comes back as an object array
        instead, ``None`` for a drug the view lacks. ``KeyError`` for an absent view or entity.
        """
        if len(ids) == 0:
            return np.empty((0, len(self.feature_names(name) or ())), dtype=np.float64)
        if self.side is Side.DRUG and any(np.ndim(views.get(name)) > 1 for views in self._features.values()):
            out = np.empty(len(ids), dtype=object)
            for index, entity in enumerate(ids):
                out[index] = self._features.get(str(entity), {}).get(name)
            return out
        rows = [np.asarray(self._features[str(eid)][name], dtype=np.float64).ravel() for eid in ids]
        return np.vstack(rows)

    def feature_names(self, name: str) -> tuple[str, ...] | None:
        """Return ordered feature/column names for a view, or None."""
        meta = self._meta_info.get(name)
        return tuple(str(n) for n in meta) if meta is not None else None

    def view_settings(self, name: str) -> dict[str, Any] | None:
        """Return the settings recorded for *name*, ``None`` when unrecorded."""
        return self._settings.get(name)

    def expression_unit(self, name: str) -> str | None:
        """No view of a mock records a unit."""
        return None

    def smiles(self, ids: np.ndarray) -> np.ndarray | None:
        """Return the SMILES of *ids* (NaN for unknown drugs), or ``None`` without SMILES."""
        if self._smiles is None:
            return None
        return np.array([self._smiles.get(str(drug), np.nan) for drug in ids], dtype=object)

    def graphs(self, ids: np.ndarray) -> list[Any] | None:
        """Return the stored ``drug_graph`` value of every drug, ``None`` when no drug has the view."""
        if not any(DRUG_GRAPH_VIEW in views for views in self._features.values()):
            return None
        return [self._features.get(str(drug), {}).get(DRUG_GRAPH_VIEW) for drug in ids]

    def tissue(self, ids: np.ndarray) -> np.ndarray | None:
        """Return the ``"tissue"`` value of every entity, NaN where it has none."""
        labels = []
        for eid in ids:
            raw = self._features.get(str(eid), {}).get("tissue")
            labels.append(np.nan if raw is None else np.asarray(raw).reshape(-1)[0])
        return np.array(labels, dtype=object)

    def uns(self, key: str) -> Any:
        """Return arbitrary metadata (e.g. ontology structures)."""
        return self._meta_info.get(key)
