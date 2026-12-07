"""Maintenance script that builds the two curated gene lists from their published sources; nothing imports it.

``landmark_genes.parquet``
    The 978 landmark genes of the L1000 assay (Subramanian et al., "A Next Generation Connectivity
    Map: L1000 Platform and the First 1,000,000 Profiles", Cell 171(6), 2017,
    doi:10.1016/j.cell.2017.10.049): the genes with ``pr_is_lm == 1`` in the gene table LINCS
    published with GEO series GSE92742, in that table's order. Columns: ``Symbol``, ``Entrez ID``,
    ``L1000 Symbol`` and ``Name`` (the table's ``pr_gene_title``).

``drug_target_genes_all_drugs.parquet``
    The genes named in the ``TARGET`` column of the GDSC screened-compounds table of release 8.5,
    over all its compounds, in order of first mention. Columns: ``Symbol`` and ``GDSC Targets``, the
    ``TARGET`` entries that name the gene.

    - **Approved symbols.** An entry that is an approved HGNC symbol names that gene as written, even
      where the compound suggests GDSC meant another gene. ``FAS`` for C-75, a fatty acid synthase
      (FASN) inhibitor, ``EIF2A`` for salubrinal, which acts on eIF2-alpha (EIF2S1), and ``PDK1``
      for KIN001-244, a PDPK1 inhibitor, are kept as GDSC wrote them.
    - **Other entries.** Every other entry is looked up in ``_gdsc_target_map.tsv`` beside this
      script, which maps it to genes with a note on each mapping. This covers protein names
      (``BCL-XL``), families (``AKT``: AKT1, AKT2, AKT3), complexes (their catalytic subunits) and
      legacy symbols. A mechanism or drug class (``DNA crosslinker``) maps to no gene.
    - **Checks.** The build fails on an entry the map lacks, on a map entry the table no longer
      uses, and on a mapped gene that is not an approved HGNC symbol, so a new release is reviewed
      entry by entry.

**Symbols** are those of the HGNC monthly archive below, except where the curated GDSC2 dataset
names a gene by one of its HGNC previous symbols. For example, the landmark SLC75A1 is ``MFSD10``
there, so ``Symbol`` is what a dataset's feature names match.

**Sources.** Each source is downloaded from a fixed URL and checked against its SHA-256. The GDSC2
file is the one :mod:`drevalpy.data.datasets` registers, read for the feature names of its
``gene_expression`` view.

**Derived lists.** Finally the script rebuilds the lists derived from these two (``*_proteomics``
and ``*_reduced``) from the shipped ``*_intersection.parquet`` files, as
:func:`~drevalpy.components.featurizers.sample.gene_lists._make_gene_lists.build_derived_lists`
does. ``tcga_autoencoder_genes_available.parquet`` also reads ``landmark_genes`` and is rebuilt by
``_make_autoencoder_gene_list.py``, which needs TCGA data.

Usage: ``python _make_source_gene_lists.py --download-dir /tmp/gene-list-sources [--gdsc2 GDSC2.h5mu]``
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import pandas as pd
from upath import UPath

from drevalpy.components.featurizers.sample.gene_lists._make_gene_lists import (
    REDUCED_OMICS,
    build_derived_lists,
)


@dataclass(frozen=True)
class Source:
    """A published file: where it is downloaded from and its SHA-256."""

    url: str
    sha256: str


SOURCES: dict[str, Source] = {
    "l1000": Source(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/GSE92742_Broad_LINCS_gene_info.txt.gz",
        "741216ccc53320119b47ab006de3bcad48963c57087c9e07f50f0d6cd088711a",
    ),
    "gdsc": Source(
        "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/screened_compounds_rel_8.5.csv",
        "d3cbb8b595980b36bf92d54af1da1dd995d2e2ce624c7cc70aacf2a754dce782",
    ),
    "hgnc": Source(
        "https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/"
        "hgnc_complete_set_2026-12-01.txt",
        "93072525b78fe9af096a1ce20faf94aaa2f82344ee45bf690bd7111cf8937d6f",
    ),
}

#: The dataset whose ``gene_expression`` feature names decide which HGNC symbol of a gene the lists use.
SYMBOL_DATASET = "GDSC2"

TARGET_MAP = "_gdsc_target_map.tsv"


@dataclass(frozen=True)
class Gene:
    """One approved HGNC gene: its symbol, Entrez ID and previous symbols."""

    symbol: str
    entrez_id: str
    previous: tuple[str, ...]


def fetch(source: Source, directory: UPath) -> UPath:
    """Download *source* into *directory* unless it is there, and check its SHA-256.

    :param source: The file to fetch.
    :param directory: Download directory.
    :returns: The local path.
    :raises ValueError: If the file's SHA-256 differs from the recorded one.
    """
    path = directory / source.url.rsplit("/", 1)[-1]
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(source.url) as response, path.open("wb") as handle:  # noqa: S310
            handle.write(response.read())
    with path.open("rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != source.sha256:
        msg = f"{path} has SHA-256 {digest}, expected {source.sha256}"
        raise ValueError(msg)
    return path


def read_hgnc(path: UPath) -> dict[str, Gene]:
    """Read the approved genes of an HGNC complete set.

    :param path: ``hgnc_complete_set`` TSV.
    :returns: Approved genes by symbol.
    """
    genes: dict[str, Gene] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            previous = tuple(symbol for symbol in row["prev_symbol"].strip('"').split("|") if symbol)
            genes[row["symbol"]] = Gene(row["symbol"], row["entrez_id"], previous)
    return genes


def dataset_genes(path: UPath) -> set[str]:
    """Return the feature names of the ``gene_expression`` view of a curated dataset.

    :param path: The dataset's ``.h5mu`` file.
    :returns: Its gene symbols.
    """
    import h5py
    from anndata.io import read_elem

    with path.open("rb") as handle, h5py.File(handle, "r") as h5:
        var = cast("pd.DataFrame", read_elem(h5["mod/gene_expression/var"]))
    return {str(name) for name in var.index}


def dataset_symbol(gene: Gene, vocabulary: set[str]) -> str:
    """Name *gene* as the curated datasets do: its symbol, or the previous symbol they use instead.

    :param gene: An approved HGNC gene.
    :param vocabulary: The dataset's gene symbols.
    :returns: The approved symbol, unless only one of its previous symbols is in *vocabulary*.
    """
    if gene.symbol in vocabulary:
        return gene.symbol
    return next((symbol for symbol in gene.previous if symbol in vocabulary), gene.symbol)


def landmark_genes(path: UPath, hgnc: Mapping[str, Gene], vocabulary: set[str]) -> pd.DataFrame:
    """Build the L1000 landmark list from the LINCS gene table.

    :param path: ``GSE92742_Broad_LINCS_gene_info.txt.gz``.
    :param hgnc: Approved HGNC genes by symbol.
    :param vocabulary: The dataset's gene symbols.
    :returns: One row per landmark, in the table's order.
    :raises ValueError: If a landmark's Entrez ID has no approved HGNC gene.
    """
    by_entrez = {gene.entrez_id: gene for gene in hgnc.values() if gene.entrez_id}
    with path.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle, delimiter="\t") if row["pr_is_lm"] == "1"]
    missing = [row["pr_gene_id"] for row in rows if row["pr_gene_id"] not in by_entrez]
    if missing:
        msg = f"No approved HGNC gene for the landmark Entrez IDs {missing}"
        raise ValueError(msg)
    return pd.DataFrame(
        {
            "Symbol": [dataset_symbol(by_entrez[row["pr_gene_id"]], vocabulary) for row in rows],
            "Entrez ID": [int(row["pr_gene_id"]) for row in rows],
            "L1000 Symbol": [row["pr_gene_symbol"] for row in rows],
            "Name": [row["pr_gene_title"] for row in rows],
        }
    )


def read_target_map(path: UPath, hgnc: Mapping[str, Gene]) -> dict[str, tuple[str, ...]]:
    """Read the reviewed mapping of GDSC ``TARGET`` entries that are not approved symbols.

    :param path: ``_gdsc_target_map.tsv``.
    :param hgnc: Approved HGNC genes by symbol.
    :returns: The genes of each entry, empty for an entry that names none.
    :raises ValueError: If an entry maps to a symbol HGNC does not approve.
    """
    with path.open(encoding="utf-8") as handle:
        mapping = {row["target"]: tuple(row["genes"].split()) for row in csv.DictReader(handle, delimiter="\t")}
    unapproved = sorted({gene for genes in mapping.values() for gene in genes} - set(hgnc))
    if unapproved:
        msg = f"{path.name} maps to symbols HGNC does not approve: {unapproved}"
        raise ValueError(msg)
    return mapping


def target_entries(path: UPath) -> list[str]:
    """Read the ``TARGET`` entries of the GDSC screened-compounds table, in table order.

    :param path: ``screened_compounds_rel_8.5.csv``.
    :returns: Every entry of every compound, repeats included.
    """
    with path.open(encoding="utf-8") as handle:
        return [
            entry
            for row in csv.DictReader(handle)
            for entry in filter(None, (part.strip() for part in (row["TARGET"] or "").split(",")))
        ]


def drug_target_genes(
    path: UPath, target_map: Mapping[str, tuple[str, ...]], hgnc: Mapping[str, Gene], vocabulary: set[str]
) -> pd.DataFrame:
    """Build the drug-target list from the GDSC screened-compounds table.

    :param path: ``screened_compounds_rel_8.5.csv``.
    :param target_map: :func:`read_target_map` of the reviewed entries.
    :param hgnc: Approved HGNC genes by symbol.
    :param vocabulary: The dataset's gene symbols.
    :returns: One row per gene, in order of first mention, with the entries that name it.
    :raises ValueError: If an entry is neither an approved symbol nor mapped, or a mapped entry is unused.
    """
    entries = target_entries(path)
    if unmapped := sorted(set(entries) - set(hgnc) - set(target_map)):
        msg = f"Add these GDSC TARGET entries to {TARGET_MAP}: {unmapped}"
        raise ValueError(msg)
    mapped = {entry for entry in entries if entry not in hgnc}
    if unused := sorted(set(target_map) - mapped):
        msg = f"{TARGET_MAP} has entries the GDSC table does not use: {unused}"
        raise ValueError(msg)
    named: dict[str, list[str]] = {}
    for entry in entries:
        for gene in (entry,) if entry in hgnc else target_map[entry]:
            if entry not in named.setdefault(gene, []):
                named[gene].append(entry)
    return pd.DataFrame(
        {
            "Symbol": [dataset_symbol(hgnc[gene], vocabulary) for gene in named],
            "GDSC Targets": ["; ".join(names) for names in named.values()],
        }
    )


def shipped_intersections(gene_lists_dir: UPath) -> dict[str, set[str]]:
    """Read the shipped ``<omic>_intersection.parquet`` files the derived lists are cut to.

    :param gene_lists_dir: Directory holding the shipped lists.
    :returns: Gene set per omic of :data:`REDUCED_OMICS`.
    """
    return {
        omic: set(pd.read_parquet(str(gene_lists_dir / f"{omic}_intersection.parquet"))["Symbol"].astype(str))
        for omic in REDUCED_OMICS
    }


def default_gdsc2_path() -> UPath:
    """Return where drevalpy caches the registered GDSC2 dataset.

    :returns: The cached ``GDSC2.h5mu``.
    """
    from drevalpy.data._paths import get_default_data_dir

    return UPath(get_default_data_dir()) / f"{SYMBOL_DATASET}.h5mu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    :param argv: Argument list, defaulting to ``sys.argv[1:]``.
    :returns: Parsed arguments with ``download_dir``, ``gdsc2`` and ``output_dir``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download-dir", required=True, help="Where the sources are downloaded to.")
    parser.add_argument("--gdsc2", default=None, help="The curated GDSC2.h5mu (default: drevalpy's cached copy).")
    parser.add_argument("--output-dir", default=None, help="Where to write the lists (default: this directory).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Rebuild ``landmark_genes``, ``drug_target_genes_all_drugs`` and the lists derived from them.

    :param argv: Argument list, defaulting to ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    gene_lists_dir = UPath(__file__).resolve().parent
    output_dir = UPath(args.output_dir) if args.output_dir else gene_lists_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    download_dir = UPath(args.download_dir)
    hgnc = read_hgnc(fetch(SOURCES["hgnc"], download_dir))
    vocabulary = dataset_genes(UPath(args.gdsc2) if args.gdsc2 else default_gdsc2_path())

    landmarks = landmark_genes(fetch(SOURCES["l1000"], download_dir), hgnc, vocabulary)
    targets = drug_target_genes(
        fetch(SOURCES["gdsc"], download_dir), read_target_map(gene_lists_dir / TARGET_MAP, hgnc), hgnc, vocabulary
    )
    tables = {"landmark_genes": landmarks, "drug_target_genes_all_drugs": targets}
    for stem, table in tables.items():
        table.to_parquet(str(output_dir / f"{stem}.parquet"), index=False, compression="zstd")
        print(f"{stem}: {len(table)} genes")
    build_derived_lists(shipped_intersections(gene_lists_dir), output_dir, output_dir, stems=tables)


if __name__ == "__main__":
    main()
