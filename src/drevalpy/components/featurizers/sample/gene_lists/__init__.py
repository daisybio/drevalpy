"""Gene-list Parquet files shipped with drevalpy, plus helpers to resolve, parse and apply them.

The Parquet files in this directory are the only source of gene lists: datasets never carry their own,
so a list name means the same genes on every dataset. :func:`resolve_gene_list` reads one by
name and :func:`select_genes` applies it to a view. A list is kept as its source publishes it,
so a dataset may lack some of its genes: :func:`select_genes` then keeps the genes the view has
and logs a warning naming the others. ``GENE_LISTS_BY_VIEW`` records which view each list
belongs to.

The maintenance scripts in this directory record how each list was made:
``_make_source_gene_lists.py`` builds ``landmark_genes`` (the L1000 landmark genes) and
``drug_target_genes_all_drugs`` (the targets GDSC annotates its compounds with) from their
published sources, ``_make_gene_lists.py`` the omic intersections and the lists derived from them,
and ``_make_autoencoder_gene_list.py`` ``tcga_autoencoder_genes_available``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from upath import UPath as Path

from drevalpy.errors import InvalidInputError, UnknownNameError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from drevalpy.types.data.feature_source import FeatureSource

__all__ = [
    "GENE_LISTS_BY_VIEW",
    "GENE_LISTS_DIR",
    "checked_view_gene_lists",
    "resolve_gene_list",
    "select_genes",
    "view_gene_union",
    "view_genes",
]

#: How many missing genes the error message names.
_MISSING_PREVIEW = 5

# The files live next to this module and are shipped as package data, so featurizers never
# depend on a downloaded ``meta`` bundle or any other external location.
GENE_LISTS_DIR = Path(__file__).resolve().parent

#: The shipped lists that apply to each sample view, in the order :func:`view_gene_union`
#: concatenates them. Every shipped list appears at least once; a test fails on a new list that
#: is not assigned here, because the synthetic datasets and the curated toy set derive the genes
#: of each view from this table.
GENE_LISTS_BY_VIEW: Final[Mapping[str, tuple[str, ...]]] = {
    "gene_expression": (
        "landmark_genes",
        "landmark_genes_reduced",
        "gene_expression_intersection",
        "gene_list_paccmann_network_prop",
        "gene_list_paccmann_network_prop_reduced",
        "drug_target_genes_all_drugs",
        "drug_target_genes_reduced",
        "tcga_autoencoder_genes_available",
    ),
    "mutations": ("mutations_intersection", "drug_target_genes_all_drugs", "drug_target_genes_reduced"),
    "copy_number_variation_gistic": (
        "copy_number_variation_gistic_intersection",
        "drug_target_genes_all_drugs",
        "drug_target_genes_reduced",
    ),
    "methylation": ("methylation_intersection",),
    "proteomics": (
        "proteomics_intersection",
        "landmark_genes_proteomics",
        "drug_target_genes_all_drugs_proteomics",
        "gene_list_paccmann_network_prop_proteomics",
    ),
}


def resolve_gene_list(name: str) -> tuple[str, ...]:
    """Return the genes of a shipped gene list, in file order and without repeats.

    :param name: Gene-list name, the filename stem such as ``landmark_genes``.
    :returns: Ordered, de-duplicated gene symbols.
    :raises UnknownNameError: If no such list is shipped; the message lists the shipped ones.
    """
    import pandas as pd

    path = GENE_LISTS_DIR / f"{name}.parquet"
    if not path.is_file():
        available = ", ".join(sorted(candidate.stem for candidate in GENE_LISTS_DIR.glob("*.parquet")))
        msg = f"Gene list {name!r} not found in {GENE_LISTS_DIR}. Available gene lists: {available}"
        raise UnknownNameError(msg)
    return tuple(dict.fromkeys(str(symbol) for symbol in pd.read_parquet(str(path), columns=["Symbol"])["Symbol"]))


def select_genes(source: FeatureSource, view: str, name: str) -> tuple[str, ...]:
    """Return the genes of list *name* that *source* holds, in list order, warning about the others.

    :param source: Feature source providing the view's feature names.
    :param view: View to read, such as ``gene_expression``.
    :param name: Gene-list name, resolved by :func:`resolve_gene_list`.
    :returns: The list's genes the view has, in list order; the column order a featurizer reads the view in.
    :raises InvalidInputError: If the view has no feature names, or none of the list's genes.
    """
    names = source.feature_names(view)
    if names is None:
        msg = f"FeatureSource has no feature names for view {view!r}"
        raise InvalidInputError(msg)
    genes = resolve_gene_list(name)
    available = {str(gene) for gene in names}
    kept = tuple(gene for gene in genes if gene in available)
    if len(kept) == len(genes):
        return genes
    missing = [gene for gene in genes if gene not in available]
    preview = ", ".join(missing[:_MISSING_PREVIEW]) + (", ..." if len(missing) > _MISSING_PREVIEW else "")
    lacks = f"view {view!r} lacks {len(missing)} of {len(genes)} genes in {name!r} (missing: {preview})"
    if not kept:
        msg = f"{lacks}. Pass gene_list=None to use every gene of the view."
        raise InvalidInputError(msg)
    logger.warning("%s; using the %d it has.", lacks, len(kept))
    return kept


def view_genes(source: FeatureSource, view: str, name: str | None) -> tuple[str, ...] | None:
    """Return the feature names a featurizer reads *view* in: the genes of list *name*, or the whole view.

    :param source: Feature source providing the view's feature names.
    :param view: View to read.
    :param name: Gene-list name, or ``None`` for every feature of the view.
    :returns: Ordered feature names, or ``None`` when *name* is ``None`` and the view has no names.
    """
    return source.feature_names(view) if name is None else select_genes(source, view, name)


def view_gene_union(view: str) -> tuple[str, ...]:
    """Return every gene the shipped lists of *view* name, each once, in first-appearance order.

    :param view: Sample view, a key of :data:`GENE_LISTS_BY_VIEW`.
    :returns: Ordered, de-duplicated genes; empty for a view without shipped lists.
    """
    genes = (gene for name in GENE_LISTS_BY_VIEW.get(view, ()) for gene in resolve_gene_list(name))
    return tuple(dict.fromkeys(genes))


def checked_view_gene_lists(
    gene_lists: Mapping[str, str | None] | None, views: tuple[str, ...]
) -> dict[str, str | None]:
    """Copy a per-view gene-list mapping after checking that it only names known views.

    :param gene_lists: Gene-list name per view, or ``None`` for no lists.
    :param views: The views the featurizer reads.
    :returns: A new mapping with the same entries.
    :raises InvalidInputError: If a key is not one of *views*.
    """
    unknown = sorted(set(gene_lists or {}) - set(views))
    if unknown:
        msg = f"gene_lists names unknown views {unknown}; choose from {list(views)}"
        raise InvalidInputError(msg)
    return dict(gene_lists or {})
