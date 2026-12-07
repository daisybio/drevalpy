"""Tests for the maintenance script that builds the curated gene lists from their published sources."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from upath import UPath

from drevalpy.components.featurizers.sample.gene_lists import GENE_LISTS_DIR
from drevalpy.components.featurizers.sample.gene_lists import _make_source_gene_lists as script

HGNC = (
    "symbol\tentrez_id\tprev_symbol\n"
    "EGFR\t1956\t\n"
    'SLC75A1\t10227\t"MFSD10|TETRAN"\n'
    "AKT1\t207\t\n"
    "AKT2\t208\t\n"
    "MTOR\t2475\tFRAP1\n"
)
VOCABULARY = {"EGFR", "MFSD10", "AKT1", "AKT2", "MTOR"}


@pytest.fixture
def hgnc(tmp_path: Path) -> dict[str, script.Gene]:
    path = tmp_path / "hgnc.txt"
    path.write_text(HGNC, encoding="utf-8")
    return script.read_hgnc(UPath(path))


def _write_target_map(path: Path, rows: list[tuple[str, str]]) -> UPath:
    lines = ["target\tgenes\tnote", *(f"{target}\t{genes}\tnote" for target, genes in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return UPath(path)


def _write_gdsc(path: Path, targets: list[str]) -> UPath:
    frame = pd.DataFrame({"DRUG_ID": range(len(targets)), "DRUG_NAME": "d", "TARGET": targets})
    frame.to_csv(path, index=False)
    return UPath(path)


def test_dataset_symbol_keeps_the_approved_symbol_or_the_previous_one_the_dataset_uses(hgnc) -> None:
    assert script.dataset_symbol(hgnc["EGFR"], VOCABULARY) == "EGFR"
    assert script.dataset_symbol(hgnc["SLC75A1"], VOCABULARY) == "MFSD10"
    assert script.dataset_symbol(hgnc["SLC75A1"], set()) == "SLC75A1"


def test_landmark_genes_keep_the_landmark_rows_in_table_order(tmp_path: Path, hgnc) -> None:
    path = tmp_path / "gene_info.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("pr_gene_id\tpr_gene_symbol\tpr_gene_title\tpr_is_lm\tpr_is_bing\n")
        handle.write(
            "10227\tMFSD10\tmajor facilitator 10\t1\t1\n208\tAKT2\tAKT 2\t0\t1\n1956\tEGFR\tEGF receptor\t1\t1\n"
        )

    table = script.landmark_genes(UPath(path), hgnc, VOCABULARY)

    assert table["Symbol"].tolist() == ["MFSD10", "EGFR"]
    assert table["Entrez ID"].tolist() == [10227, 1956]
    assert table["L1000 Symbol"].tolist() == ["MFSD10", "EGFR"]
    assert table["Name"].tolist() == ["major facilitator 10", "EGF receptor"]


def test_landmark_genes_need_an_hgnc_gene_for_every_landmark(tmp_path: Path, hgnc) -> None:
    path = tmp_path / "gene_info.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("pr_gene_id\tpr_gene_symbol\tpr_gene_title\tpr_is_lm\tpr_is_bing\n99\tX\tx\t1\t1\n")
    with pytest.raises(ValueError, match=r"Entrez IDs \['99'\]"):
        script.landmark_genes(UPath(path), hgnc, VOCABULARY)


def test_drug_target_genes_take_symbols_as_written_and_map_the_other_entries(tmp_path: Path, hgnc) -> None:
    target_map = script.read_target_map(
        _write_target_map(tmp_path / "map.tsv", [("AKT", "AKT1 AKT2"), ("mTORC1", "MTOR"), ("DNA crosslinker", "")]),
        hgnc,
    )
    gdsc = _write_gdsc(tmp_path / "gdsc.csv", ["EGFR, AKT", "mTORC1, AKT1", "DNA crosslinker", "MTOR"])

    table = script.drug_target_genes(gdsc, target_map, hgnc, VOCABULARY)

    assert table["Symbol"].tolist() == ["EGFR", "AKT1", "AKT2", "MTOR"]
    assert table["GDSC Targets"].tolist() == ["EGFR", "AKT; AKT1", "AKT", "mTORC1; MTOR"]


@pytest.mark.parametrize(
    ("rows", "targets", "match"),
    [
        ([], ["EGFR, PI3K"], r"Add these GDSC TARGET entries.*\['PI3K'\]"),
        ([("AKT", "AKT1"), ("BET", "AKT2")], ["AKT"], r"does not use: \['BET'\]"),
    ],
)
def test_drug_target_genes_fail_on_unmapped_or_unused_entries(tmp_path: Path, hgnc, rows, targets, match) -> None:
    target_map = script.read_target_map(_write_target_map(tmp_path / "map.tsv", rows), hgnc)
    with pytest.raises(ValueError, match=match):
        script.drug_target_genes(_write_gdsc(tmp_path / "gdsc.csv", targets), target_map, hgnc, VOCABULARY)


def test_the_target_map_names_only_approved_symbols(tmp_path: Path, hgnc) -> None:
    with pytest.raises(ValueError, match=r"does not approve: \['NOTAGENE'\]"):
        script.read_target_map(_write_target_map(tmp_path / "map.tsv", [("X", "EGFR NOTAGENE")]), hgnc)


def test_fetch_checks_the_sha256_of_the_downloaded_file(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_bytes(b"payload")
    good = script.Source("https://example.org/file.txt", hashlib.sha256(b"payload").hexdigest())
    assert script.fetch(good, UPath(tmp_path)) == UPath(tmp_path) / "file.txt"
    with pytest.raises(ValueError, match="has SHA-256"):
        script.fetch(script.Source(good.url, "0" * 64), UPath(tmp_path))


@pytest.mark.slow
def test_dataset_genes_read_the_gene_expression_feature_names(tmp_path: Path) -> None:
    import anndata
    import mudata

    view = anndata.AnnData(np.zeros((1, 2), dtype=np.float32), var=pd.DataFrame(index=["EGFR", "MFSD10"]))
    mudata.MuData({"gene_expression": view}).write(tmp_path / "data.h5mu")

    assert script.dataset_genes(UPath(tmp_path / "data.h5mu")) == {"EGFR", "MFSD10"}


def test_every_shipped_target_map_entry_has_a_note() -> None:
    table = pd.read_csv(str(GENE_LISTS_DIR / script.TARGET_MAP), sep="\t", keep_default_na=False)
    assert list(table.columns) == ["target", "genes", "note"]
    assert table["target"].is_unique
    assert (table["note"] != "").all()


def test_the_shipped_lists_carry_their_source_columns() -> None:
    landmarks = pd.read_parquet(str(GENE_LISTS_DIR / "landmark_genes.parquet"))
    targets = pd.read_parquet(str(GENE_LISTS_DIR / "drug_target_genes_all_drugs.parquet"))
    assert list(landmarks.columns) == ["Symbol", "Entrez ID", "L1000 Symbol", "Name"]
    assert len(landmarks) == landmarks["Entrez ID"].nunique() == 978
    assert list(targets.columns) == ["Symbol", "GDSC Targets"]
    assert targets["Symbol"].is_unique


def test_fetch_downloads_a_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return b"payload"

    monkeypatch.setattr(script.urllib.request, "urlopen", lambda url: Response())
    source = script.Source("https://example.org/new.txt", hashlib.sha256(b"payload").hexdigest())

    assert script.fetch(source, UPath(tmp_path / "downloads")).read_bytes() == b"payload"


def test_the_default_gdsc2_path_is_in_the_drevalpy_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DREVALPY_CACHE_DIR", str(tmp_path))
    assert script.default_gdsc2_path() == UPath(tmp_path) / "GDSC2.h5mu"


@pytest.mark.slow
def test_main_writes_both_lists_and_their_derived_lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import anndata
    import mudata

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / "hgnc.txt").write_text(HGNC, encoding="utf-8")
    with gzip.open(downloads / "gene_info.txt.gz", "wt", encoding="utf-8") as handle:
        handle.write(
            "pr_gene_id\tpr_gene_symbol\tpr_gene_title\tpr_is_lm\tpr_is_bing\n1956\tEGFR\tEGF receptor\t1\t1\n"
        )
    _write_gdsc(downloads / "gdsc.csv", ["EGFR, AKT"])
    sources = {}
    for key, name in (("hgnc", "hgnc.txt"), ("l1000", "gene_info.txt.gz"), ("gdsc", "gdsc.csv")):
        digest = hashlib.sha256((downloads / name).read_bytes()).hexdigest()
        sources[key] = script.Source(f"https://example.org/{name}", digest)
    monkeypatch.setattr(script, "SOURCES", sources)
    monkeypatch.setattr(script, "read_target_map", lambda path, hgnc: {"AKT": ("AKT1",)})
    view = anndata.AnnData(np.zeros((1, 2), dtype=np.float32), var=pd.DataFrame(index=["EGFR", "AKT1"]))
    mudata.MuData({"gene_expression": view}).write(tmp_path / "GDSC2.h5mu")
    out = tmp_path / "out"

    script.main(["--download-dir", str(downloads), "--gdsc2", str(tmp_path / "GDSC2.h5mu"), "--output-dir", str(out)])

    assert pd.read_parquet(out / "landmark_genes.parquet")["Symbol"].tolist() == ["EGFR"]
    assert pd.read_parquet(out / "drug_target_genes_all_drugs.parquet")["Symbol"].tolist() == ["EGFR", "AKT1"]
    assert {path.name for path in out.glob("*_reduced.parquet")} == {
        "landmark_genes_reduced.parquet",
        "drug_target_genes_reduced.parquet",
    }
