"""Stored MuData names behind the public view names.

Configs, recipes and predictor code address a view by its public name. The
name stored in a ``.h5mu`` file can differ. ``copy_number_variation_gistic`` is the
public name, which the published files store, while the synthetic datasets store the
modality as ``copy_number_variation``. Every read of ``MuData.mod`` by a
caller-supplied view goes through :func:`find_view`, which prefers the name as
written and falls back to the stored name, so both kinds of file are read.
:func:`stored_view_name` is the name the synthetic datasets write and
:func:`public_view_name` its inverse, for messages and listings. All three
pass a name that is not in the map through unchanged, so custom matrices and
non-omics views keep working.

The constants below are the one spelling of every other storage name a reader of the
MuData needs: the ``obs`` and ``var`` columns, the ``uns`` keys and the study separator of sample IDs.
"""

from __future__ import annotations

from collections.abc import Container
from types import MappingProxyType
from typing import Final

#: Column of the sample metadata (``mdata.obs``) holding the tissue label; also its view name.
TISSUE_IDENTIFIER: Final = "tissue"
#: Column of ``response.var`` holding each drug's canonical SMILES; also its view name.
SMILES_COLUMN: Final = "canonical_smiles"
#: Column of ``response.var`` listing every target gene of each drug, from Probes & Drugs; also its
#: view name. :meth:`~drevalpy.types.data.feature_source.FeatureSource.target_genes` parses it.
TARGET_GENES_COLUMN: Final = "target_gene_all"
#: Column of ``response.var`` holding the IDs each drug has in its source dataset (GDSC ``DRUG_ID``),
#: ``;``-separated when several source drugs were merged into one; also its view name.
#: :meth:`~drevalpy.types.data.feature_source.FeatureSource.native_ids` parses it.
NATIVE_IDS_COLUMN: Final = "native_ids"
#: Separator of the IDs in :data:`NATIVE_IDS_COLUMN`.
NATIVE_IDS_SEPARATOR: Final = ";"
#: What a curated annotation column of ``obs`` or ``var`` holds where nothing is known.
UNKNOWN_ANNOTATION: Final = "unknown"
#: View name of the drug graphs, which are stored under :data:`DRUG_GRAPHS_KEY`.
DRUG_GRAPH_VIEW: Final = "drug_graph"
#: ``mdata.uns`` key of the drug graphs, ``{drug_id: {"x", "edge_index", "edge_attr"}}``.
DRUG_GRAPHS_KEY: Final = "drug_graphs"
#: ``mdata.uns`` key of the pathway gene sets, as GMT text.
PATHWAYS_GMT_KEY: Final = "pathways_gmt"
#: ``mdata.uns`` key of the SparseGO ontology mapping.
SPARSEGO_KEY: Final = "sparsego"
#: Key in the ``uns`` of the response modality naming the measure its ``X`` holds, such as ``pEC50``.
#: :class:`~drevalpy.types.data.dataset.Dataset` rejects a response without it.
X_MEASURE_KEY: Final = "x_column"
#: Key in the ``uns`` of an expression modality naming its unit, such as ``log2_tpm_plus_1``.
EXPRESSION_UNIT_KEY: Final = "expression_unit"
#: Key in the ``uns`` of a modality mapping each layer to its unit, such as ``{"counts": "rsem_expected_count"}``.
LAYER_UNITS_KEY: Final = "layer_units"
#: ``mdata.uns`` key of the settings of precomputed views, a JSON object ``{side: {view: settings}}``.
PRECOMPUTED_VIEWS_KEY: Final = "precomputed_views"
#: Separates the study from the source sample ID in the sample IDs of a concatenated dataset;
#: the ``"study"`` grouping of :mod:`drevalpy.evaluation._grouping` reads it back.
STUDY_SEPARATOR: Final = "::"

_STORED_NAMES: Final = MappingProxyType({"copy_number_variation_gistic": "copy_number_variation"})
_PUBLIC_NAMES: Final = MappingProxyType({stored: public for public, stored in _STORED_NAMES.items()})


def stored_view_name(view: str) -> str:
    """Translate a public view name into the name stored in the MuData.

    :param view: Public view name, e.g. ``"copy_number_variation_gistic"``.
    :returns: The modality name to look up in ``MuData.mod``.
    """
    return _STORED_NAMES.get(view, view)


def public_view_name(stored: str) -> str:
    """Translate a stored name back into the view name users write.

    :param stored: Modality name as stored in the MuData.
    :returns: The public view name, or *stored* unchanged if it has none.
    """
    return _PUBLIC_NAMES.get(stored, stored)


def find_view(view: str, available: Container[str]) -> str | None:
    """Pick the stored modality that holds *view*.

    :param view: Public view name, e.g. ``"copy_number_variation_gistic"``.
    :param available: Modality names present in the MuData.
    :returns: *view* itself if stored under that name, else its :func:`stored_view_name` if
        stored, else ``None``.
    """
    for name in (view, stored_view_name(view)):
        if name in available:
            return name
    return None
