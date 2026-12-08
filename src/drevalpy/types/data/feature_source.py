"""Feature access for featurizers: one :class:`FeatureSource` per entity side of a dataset.

A ``FeatureSource(dataset, side)`` is the only way a featurizer reads a dataset. Its views by
side:

- sample: dense views are MuData modalities (looked up through
  :func:`~drevalpy.types.data.views.find_view`) or, when no modality has the name,
  ``response.obsm`` keys such as ``pathway_features``; :meth:`FeatureSource.tissue` reads the
  ``tissue`` column of the sample metadata.
- drug: dense views are ``response.varm`` keys; :meth:`FeatureSource.smiles` reads the
  ``canonical_smiles`` column of ``response.var``, :meth:`FeatureSource.target_genes` its
  ``target_gene_all`` column and :meth:`FeatureSource.graphs` the graphs in
  ``mdata.uns["drug_graphs"]``.

Dense views come back as float32 rows aligned to the requested IDs, NaN rows for unknown IDs.
A sample view stored as a modality may carry further matrices of the same shape as layers, such
as the raw ``counts`` behind ``gene_expression``; :meth:`FeatureSource.layers` lists them and
``view(name, ids, layer=...)`` reads one.

A view written by :func:`drevalpy.data.precompute.precompute` has the settings it was computed
with recorded under :data:`~drevalpy.types.data.views.PRECOMPUTED_VIEWS_KEY` in ``mdata.uns``;
:meth:`FeatureSource.view_settings` reads them.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from drevalpy.errors import InvalidInputError
from drevalpy.types.data.dataset import Dataset
from drevalpy.types.data.dataset._anndata import precomputed_views, to_dense
from drevalpy.types.data.views import (
    DRUG_GRAPH_VIEW,
    DRUG_GRAPHS_KEY,
    EXPRESSION_UNIT_KEY,
    LAYER_UNITS_KEY,
    NATIVE_IDS_COLUMN,
    NATIVE_IDS_SEPARATOR,
    SMILES_COLUMN,
    TARGET_GENES_COLUMN,
    TISSUE_IDENTIFIER,
    UNKNOWN_ANNOTATION,
    find_view,
    public_view_name,
)

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


class Side(StrEnum):
    """The entity side a featurizer reads: the samples or the drugs."""

    SAMPLE = "sample"
    DRUG = "drug"

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        """Reject an unknown side with the list of known ones.

        :param value: The name that matched no member.
        :raises ValueError: Always.
        """
        raise ValueError(f"Unknown side {value!r}. Available: {', '.join(cls)}")


class FeatureSource:
    """The views of one entity side of a dataset, as featurizers read them."""

    def __init__(self, dataset: Dataset, side: Side | str) -> None:
        """Wrap *dataset* for feature access on *side*.

        :param dataset: The backing dataset.
        :param side: The side to read; anything but ``"sample"`` or ``"drug"`` raises ``ValueError``.
        """
        self.side = Side(side)
        self._dataset = dataset

    def _require_side(self, expected: Side) -> None:
        """Reject calls made on the wrong entity side."""
        if self.side != expected:
            msg = f"This accessor requires a {expected.value!r} FeatureSource, got {self.side.value!r}."
            raise ValueError(msg)

    def _dense(self, name: str) -> tuple[Any, Any, Any] | None:
        """Return ``(index, matrix, raw_feature_names)`` for dense view *name*, or ``None`` if absent."""
        mdata = self._dataset.mdata
        response = self._dataset.response
        if self.side == Side.DRUG:
            varm = response.varm or {}
            if name not in varm:
                return None
            data = varm[name]
            names = data.columns if hasattr(data, "columns") else (range(data.shape[1]) if data.ndim > 1 else None)
            return response.var_names, data, names
        if name != "response":
            stored = find_view(name, mdata.mod)
            if stored is not None:
                mod = mdata.mod[stored]
                return mod.obs_names, mod.X, mod.var_names
        if name in response.obsm:
            return response.obs_names, response.obsm[name], None
        return None

    def _available_dense_views(self) -> list[str]:
        """Return the sorted public names of every dense view on this side."""
        response = self._dataset.response
        if self.side == Side.DRUG:
            return sorted(response.varm or ())
        modalities = (public_view_name(key) for key in self._dataset.mdata.mod if key != "response")
        return sorted({*modalities, *response.obsm})

    def entity_ids(self) -> np.ndarray:
        """Return the ID of every entity of this side in the response matrix.

        :returns: Sample IDs on a sample source, drug IDs on a drug source.
        """
        return self._dataset.sample_ids if self.side == Side.SAMPLE else self._dataset.drug_ids

    def __contains__(self, name: str) -> bool:
        """Return whether the dataset holds view *name* for this side.

        Besides the dense views, the sample side has ``"tissue"`` (sample metadata) and the drug
        side ``"canonical_smiles"``, ``"target_gene_all"`` and ``"native_ids"`` (``response.var`` columns) and
        ``"drug_graph"`` (graphs in ``mdata.uns``).

        :param name: View name.
        :returns: ``True`` when *name* can be read from this source.
        """
        if self.side == Side.SAMPLE and name == TISSUE_IDENTIFIER:
            return TISSUE_IDENTIFIER in self._dataset.sample_meta.columns
        if self.side == Side.DRUG and name in (SMILES_COLUMN, TARGET_GENES_COLUMN, NATIVE_IDS_COLUMN):
            return name in self._dataset.response.var.columns
        if self.side == Side.DRUG and name == DRUG_GRAPH_VIEW:
            return DRUG_GRAPHS_KEY in self._dataset.mdata.uns
        return self._dense(name) is not None

    def layers(self, name: str) -> tuple[str, ...]:
        """Return the layers of sample view *name*, the matrices ``view(name, ids, layer=...)`` reads.

        :param name: View name.
        :returns: Layer names, sorted; empty for a drug view, a view stored outside a modality, or an
            absent view.
        """
        stored = None if self.side == "drug" else find_view(name, self._dataset.mdata.mod)
        if stored is None:
            return ()
        return tuple(sorted(str(key) for key in self._dataset.mdata.mod[stored].layers.keys() if key is not None))

    def view(self, name: str, ids: np.ndarray, *, layer: str | None = None) -> np.ndarray:
        """Return the ``(len(ids), n_features)`` float32 matrix of dense view *name*.

        :param name: View name.
        :param ids: Entity IDs, in row order; an ID the view lacks gets a NaN row and a warning.
        :param layer: A layer of the view to read instead of the view itself, such as ``"counts"``;
            see :meth:`layers`. Its columns are the view's :meth:`feature_names`.
        :returns: One row per ID.
        :raises KeyError: If this side has no dense view *name*, or the view has no such *layer*.
        :raises InvalidInputError: If the drug view is an object array of per-drug arrays (such as ragged
            MolGNet node features), which has no matrix form.
        """
        import pandas as pd

        found = self._dense(name)
        if found is None:
            raise KeyError(
                f"{self.side.capitalize()} view '{name}' not found. Available: {self._available_dense_views()}"
            )
        index, data, _ = found
        if layer is not None:
            if layer not in self.layers(name):
                raise KeyError(
                    f"{self.side.capitalize()} view '{name}' has no layer '{layer}'. Available: "
                    f"{list(self.layers(name))}"
                )
            layers = self._dataset.mdata.mod[str(find_view(name, self._dataset.mdata.mod))].layers or {}
            data = layers[layer]
        data = np.asarray(to_dense(data))
        if data.dtype == object:
            try:
                data = data.astype(np.float32)
            except (ValueError, TypeError) as err:
                msg = (
                    f"View '{name}' is an object array (one array per entity, such as ragged per-atom node "
                    "features) and cannot be read as a (n_entities, n_features) matrix. A .h5mu file cannot "
                    "store such a view; remove the key so the featurizer computes it from the SMILES instead."
                )
                raise InvalidInputError(msg) from err
        return _aligned_rows(pd.Index(index), np.asarray(ids, dtype=str), data, self.side)

    def feature_names(self, name: str) -> tuple[str, ...] | None:
        """Return the ordered feature names of dense view *name*.

        :param name: View name.
        :returns: Column names (positions as strings for an unnamed drug view), or ``None`` when the view is
            absent or, as for ``response.obsm`` views, has no names.
        """
        found = self._dense(name)
        if found is None or found[2] is None:
            return None
        return tuple(str(col) for col in found[2])

    def view_settings(self, name: str) -> dict[str, Any] | None:
        """Return the settings view *name* was precomputed with, or ``None`` when none are recorded.

        :param name: View name.
        :returns: The recorded settings; ``None`` for a view the dataset ships without a record.
        """
        return precomputed_views(self._dataset.mdata).get(self.side, {}).get(name)

    def expression_unit(self, name: str, layer: str | None = None) -> str | None:
        """Return the unit of sample view *name*, or of one of its layers.

        The view's unit is ``expression_unit`` in the view's ``uns``; a layer's is its entry in
        ``uns["layer_units"]``, such as ``rsem_expected_count`` for ``counts``.

        Requires a sample source (raises ``ValueError`` on a drug source).

        :param name: View name.
        :param layer: Layer whose unit to return; ``None`` returns the view's.
        :returns: The unit, or ``None`` when the view is absent or records none.
        """
        self._require_side(Side.SAMPLE)
        if name == "response":
            return None
        stored = find_view(name, self._dataset.mdata.mod)
        if stored is None:
            return None
        uns = self._dataset.mdata.mod[stored].uns
        unit = uns.get(EXPRESSION_UNIT_KEY) if layer is None else (uns.get(LAYER_UNITS_KEY) or {}).get(layer)
        return None if unit is None else str(unit)

    def smiles(self, ids: np.ndarray) -> np.ndarray | None:
        """Return the canonical SMILES of the drugs *ids*.

        Requires a drug source (raises ``ValueError`` on a sample source).

        A drug whose SMILES is empty or blank is as missing as an unknown one: curated datasets
        store an empty string for a drug without a public structure (the ``GDSC_<n>`` IDs of GDSC).

        :param ids: Drug IDs.
        :returns: One SMILES string per ID (NaN for unknown drugs and empty SMILES), or ``None`` when
            the dataset has none.
        """
        self._require_side(Side.DRUG)
        var = self._dataset.response.var
        if SMILES_COLUMN not in var.columns:
            return None
        smiles = var[SMILES_COLUMN].astype(object).reindex(np.asarray(ids, dtype=str))
        blank = smiles.map(lambda value: isinstance(value, str) and not value.strip()).astype(bool)
        return smiles.mask(blank).to_numpy(dtype=object, na_value=np.nan)

    def target_genes(self, ids: np.ndarray) -> list[frozenset[str]] | None:
        """Return the target genes of the drugs *ids*, from the ``target_gene_all`` annotation.

        Requires a drug source (raises ``ValueError`` on a sample source).

        The curated datasets list every Probes & Drugs target of a drug, separated by ``|``. One
        target may be a complex or family of several genes, separated by ``,``
        (``MAP2K1,MAP2K2``), and contributes each of them. A drug without an annotation holds
        ``unknown``.

        :param ids: Drug IDs.
        :returns: One set of gene symbols per ID, empty for an unknown drug and for one without an
            annotation, or ``None`` when the dataset has no ``target_gene_all`` column.
        """
        self._require_side(Side.DRUG)
        var = self._dataset.response.var
        if TARGET_GENES_COLUMN not in var.columns:
            return None
        entries = var[TARGET_GENES_COLUMN].astype(object).reindex(np.asarray(ids, dtype=str))
        return [_parse_target_genes(entry) for entry in entries]

    def native_ids(self, ids: np.ndarray) -> list[tuple[str, ...]] | None:
        """Return the IDs the drugs *ids* have in their source dataset, such as the GDSC ``DRUG_ID``.

        Requires a drug source (raises ``ValueError`` on a sample source).

        The drug IDs of a curated dataset are canonical (PubChem CIDs); this column keeps the labels the input
        table used, ``;``-separated when several source drugs became one.

        :param ids: Drug IDs.
        :returns: One tuple of source IDs per ID, in the order the column lists them, empty for an unknown drug and for
            one without an annotation, or ``None`` when the dataset has no ``native_ids`` column.
        """
        self._require_side(Side.DRUG)
        var = self._dataset.response.var
        if NATIVE_IDS_COLUMN not in var.columns:
            return None
        entries = var[NATIVE_IDS_COLUMN].astype(object).reindex(np.asarray(ids, dtype=str))
        return [
            tuple(part for part in map(str.strip, entry.split(NATIVE_IDS_SEPARATOR)) if part)
            if isinstance(entry, str)
            else ()
            for entry in entries
        ]

    def graphs(self, ids: np.ndarray) -> list[dict[str, np.ndarray] | None] | None:
        """Return the stored graph of every drug in *ids*.

        Each graph dict has the keys ``"x"``, ``"edge_index"`` and ``"edge_attr"``. Requires a drug
        source (raises ``ValueError`` on a sample source).

        :param ids: Drug IDs.
        :returns: One graph per ID (``None`` for a drug without one), or ``None`` when none are stored.
        """
        self._require_side(Side.DRUG)
        graphs = self._dataset.mdata.uns.get(DRUG_GRAPHS_KEY)
        if graphs is None:
            return None
        return [graphs.get(drug_id) for drug_id in np.asarray(ids, dtype=str)]

    def tissue(self, ids: np.ndarray) -> np.ndarray | None:
        """Return the tissue label of every sample in *ids*.

        Requires a sample source (raises ``ValueError`` on a drug source).

        :param ids: Sample IDs.
        :returns: One label per ID (NaN for unknown samples), or ``None`` when the dataset has no tissues.
        """
        self._require_side(Side.SAMPLE)
        if TISSUE_IDENTIFIER not in self._dataset.sample_meta.columns:
            return None
        return self._dataset.sample_column(TISSUE_IDENTIFIER, ids)

    def uns(self, key: str) -> Any:
        """Return the dataset-level auxiliary value stored under *key* in ``mdata.uns``.

        :param key: ``mdata.uns`` key, such as ``"pathways_gmt"`` or ``"sparsego"``.
        :returns: The stored value, or ``None`` when the dataset has none.
        """
        return self._dataset.mdata.uns.get(key)


def _parse_target_genes(entry: object) -> frozenset[str]:
    """Return the gene symbols of one ``target_gene_all`` entry.

    :param entry: ``|``-separated targets, each a gene or ``,``-separated genes; a missing value
        (NaN, ``None``) or ``unknown`` names none.
    :returns: Every gene the entry names.
    """
    if not isinstance(entry, str):
        return frozenset()
    genes = (gene.strip() for target in entry.split("|") for gene in target.split(","))
    return frozenset(gene for gene in genes if gene and gene.lower() != UNKNOWN_ANNOTATION)


def _aligned_rows(index: pd.Index, ids: np.ndarray, data: np.ndarray, side: Side) -> np.ndarray:
    """Return the rows of *data* for *ids* as float32, a NaN row and one warning for the IDs *index* lacks.

    :param index: Entity IDs of the rows of *data*.
    :param ids: The requested IDs, in row order.
    :param data: The view matrix.
    :param side: Side of the view, which names the IDs in the warning.
    :returns: One row per ID.
    """
    positions = index.get_indexer(ids)
    missing = positions == -1
    if missing.any():
        logger.warning(
            "%d of %d %s IDs not found (first few: %s). Returning NaN rows.",
            missing.sum(),
            len(ids),
            side,
            ids[missing][:5].tolist(),
        )
    result = np.full((len(ids), data.shape[1]), np.nan, dtype=np.float32)
    result[~missing] = data[positions[~missing]]
    return result
