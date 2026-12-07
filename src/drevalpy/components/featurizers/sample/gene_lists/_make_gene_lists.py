"""Maintenance script that records how the gene-list files were made; only ``_make_source_gene_lists`` uses it.

It reads ``<data-path>/<DATASET>/<omic>.csv`` tables (a sample-ID column, then one column per
gene; not in the repository) and writes one-column ``Symbol`` Parquet files into
``--output-dir`` (this directory by default):

* ``<omic>_intersection.parquet``: the genes of that omic in every dataset of :data:`OMIC_DATASETS`;
* per curated list, the list restricted to the proteomics intersection and to the genes of the
  :data:`REDUCED_OMICS` intersections, under the names of :data:`DERIVED_STEMS`, in the curated
  list's order.

``landmark_genes`` and ``drug_target_genes_all_drugs`` are built from their published sources by
``_make_source_gene_lists.py``, which then rederives their lists from the shipped intersections.
``gene_list_paccmann_network_prop`` is an input of unrecorded origin, read from this directory.

``CCLE`` is the only proteomics source, but :data:`OMIC_DATASETS` lists no proteomics dataset, so a
rerun raises in :func:`gene_intersection`; the shipped proteomics files were made before the
CurveCurator refit. Add ``CCLE`` to its ``"proteomics"`` entry to regenerate them from its refit.

Usage: ``python _make_gene_lists.py --data-path /path/to/data``
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable

import pandas as pd
from upath import UPath

#: The datasets the lists are built from: those with gene expression, the omic every list needs.
ALL_DATASETS: tuple[str, ...] = ("BeatAML2", "CTRPv1", "CTRPv2", "GDSC1", "GDSC2", "PDX_Bruna")

#: Datasets that carry each omic. Only these are intersected for that omic, because a
#: dataset without the measurement would empty the intersection.
OMIC_DATASETS: dict[str, tuple[str, ...]] = {
    "copy_number_variation_gistic": ("CTRPv1", "CTRPv2", "GDSC1", "GDSC2", "PDX_Bruna"),
    "gene_expression": ALL_DATASETS,
    "methylation": ("CTRPv1", "CTRPv2", "GDSC1", "GDSC2"),
    "mutations": ("CTRPv1", "CTRPv2", "GDSC1", "GDSC2"),
    # Proteomics was CCLE-only (see the module docstring). Left empty on purpose so a re-run
    # fails loudly instead of writing an empty intersection over the shipped Parquet file.
    "proteomics": (),
}

#: Curated input list -> (proteomics-restricted output stem, reduced output stem). The
#: reduced drug-target file drops the ``_all_drugs`` part of its name; that asymmetry is
#: inherited from the shipped files and must be preserved.
DERIVED_STEMS: dict[str, tuple[str, str]] = {
    "landmark_genes": ("landmark_genes_proteomics", "landmark_genes_reduced"),
    "drug_target_genes_all_drugs": ("drug_target_genes_all_drugs_proteomics", "drug_target_genes_reduced"),
    "gene_list_paccmann_network_prop": (
        "gene_list_paccmann_network_prop_proteomics",
        "gene_list_paccmann_network_prop_reduced",
    ),
}

_OPTIONAL_SAMPLE_COLUMNS = frozenset({"cellosaurus_id", "cell_line_name"})

#: Omics whose intersections define the "reduced" gene universe. Methylation is excluded:
#: its columns are genomic ranges, not gene symbols.
REDUCED_OMICS: tuple[str, ...] = ("copy_number_variation_gistic", "gene_expression", "mutations", "proteomics")


def read_omic_genes(dataset: str, data_path: UPath, omic: str) -> set[str]:
    """Return the gene columns of one dataset's omic table.

    :param dataset: Registered dataset name, e.g. ``"GDSC1"``.
    :param data_path: Directory holding one subdirectory per dataset.
    :param omic: Omic file stem, e.g. ``"gene_expression"``.
    :returns: Gene symbols (or, for methylation, genomic ranges) measured in that dataset.
    """
    frame = pd.read_csv(data_path / dataset / f"{omic}.csv", index_col=0)
    return {str(column) for column in frame.columns if column not in _OPTIONAL_SAMPLE_COLUMNS}


def gene_intersection(datasets: Iterable[str], data_path: UPath, omic: str) -> set[str]:
    """Intersect the genes measured for one omic across several datasets.

    :param datasets: Registered dataset names to intersect.
    :param data_path: Directory holding one subdirectory per dataset.
    :param omic: Omic file stem, e.g. ``"mutations"``.
    :returns: Genes present in every given dataset.
    :raises ValueError: If no dataset was given.
    """
    shared: set[str] | None = None
    for dataset in datasets:
        print(f"Processing {dataset} ({omic})...")
        genes = read_omic_genes(dataset, data_path, omic)
        shared = genes if shared is None else shared & genes
    if shared is None:
        msg = f"No datasets given for omic {omic!r}"
        raise ValueError(msg)
    return shared


def write_symbols(symbols: Iterable[str], path: UPath) -> None:
    """Write gene symbols as a one-column ``Symbol`` Parquet file.

    :param symbols: Gene symbols to write.
    :param path: Destination Parquet path.
    """
    pd.DataFrame({"Symbol": list(symbols)}).to_parquet(str(path), index=False, compression="zstd")


def read_curated_symbols(stem: str, gene_lists_dir: UPath) -> list[str]:
    """Read the ``Symbol`` column of a curated gene list checked into this directory.

    :param stem: Filename stem without ``.parquet``.
    :param gene_lists_dir: Directory holding the curated lists.
    :returns: Curated gene symbols in list order, the order derived lists keep.
    """
    return [str(symbol) for symbol in pd.read_parquet(str(gene_lists_dir / f"{stem}.parquet"))["Symbol"]]


def build_intersections(data_path: UPath, output_dir: UPath) -> dict[str, set[str]]:
    """Write one ``<omic>_intersection.parquet`` per omic and return the gene sets.

    :param data_path: Directory holding one subdirectory per dataset.
    :param output_dir: Directory the lists are written to.
    :returns: Mapping of omic name to the intersected gene set.
    """
    intersections: dict[str, set[str]] = {}
    for omic, datasets in OMIC_DATASETS.items():
        genes = gene_intersection(datasets, data_path, omic)
        intersections[omic] = genes
        write_symbols(genes, output_dir / f"{omic}_intersection.parquet")
        print(f"{omic}: {len(genes)} genes shared by {', '.join(datasets)}")
    return intersections


def build_derived_lists(
    intersections: dict[str, set[str]],
    gene_lists_dir: UPath,
    output_dir: UPath,
    stems: Iterable[str] = tuple(DERIVED_STEMS),
) -> None:
    """Restrict each curated list to the proteomics and reduced gene universes.

    :param intersections: Per-omic gene sets from :func:`build_intersections`.
    :param gene_lists_dir: Directory holding the curated input lists.
    :param output_dir: Directory the derived lists are written to.
    :param stems: The curated lists of :data:`DERIVED_STEMS` to derive from.
    """
    proteomics = intersections["proteomics"]
    reduced_universe = set.intersection(*(intersections[omic] for omic in REDUCED_OMICS))
    print(f"reduced universe: {len(reduced_universe)} genes shared by {', '.join(REDUCED_OMICS)}")

    for stem in stems:
        proteomics_stem, reduced_stem = DERIVED_STEMS[stem]
        curated = read_curated_symbols(stem, gene_lists_dir)
        in_proteomics = [symbol for symbol in curated if symbol in proteomics]
        in_reduced = [symbol for symbol in curated if symbol in reduced_universe]
        write_symbols(in_proteomics, output_dir / f"{proteomics_stem}.parquet")
        write_symbols(in_reduced, output_dir / f"{reduced_stem}.parquet")
        print(f"{stem}: {len(in_proteomics)} proteomics, {len(in_reduced)} reduced")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    :param argv: Argument list, defaulting to ``sys.argv[1:]``.
    :returns: Parsed arguments with ``data_path`` and ``output_dir``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-path",
        default="data",
        help="Directory holding one subdirectory of raw omics CSVs per dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write the gene lists (default: the directory of this script).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Regenerate every gene list shipped in this directory.

    :param argv: Argument list, defaulting to ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    gene_lists_dir = UPath(__file__).resolve().parent
    output_dir = UPath(args.output_dir) if args.output_dir else gene_lists_dir
    data_path = UPath(args.data_path)

    intersections = build_intersections(data_path, output_dir)
    build_derived_lists(intersections, gene_lists_dir, output_dir)


if __name__ == "__main__":
    main()
