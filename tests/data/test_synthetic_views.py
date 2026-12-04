"""Tests for the omics (sample) half of ``synthetic``: the feature names it falls back to and the edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from drevalpy.components.featurizers.sample.gene_lists import view_gene_union
from drevalpy.data._synthetic_omics import gene_symbols, omics_anndata, payload_genes, view_feature_names
from drevalpy.errors import InvalidInputError

pytestmark = pytest.mark.slow


def test_gene_symbols_are_the_packaged_landmark_prefix_and_too_many_ask_for_explicit_names():
    assert gene_symbols(3) == gene_symbols(5)[:3]
    assert len(set(gene_symbols(20))) == 20
    with pytest.raises(InvalidInputError, match="pass feature_names"):
        gene_symbols(100_000)


def test_a_wider_methylation_request_pads_with_distinct_genomic_windows_after_the_shipped_sites():
    shipped = list(view_gene_union("methylation"))

    names = view_feature_names("methylation", None, len(shipped) + 4)

    assert names[: len(shipped)] == shipped
    assert len(names) == len(set(names)) == len(shipped) + 4
    assert all(name.startswith("chr") for name in names[len(shipped) :])


def test_without_a_gene_view_the_payload_genes_fall_back_to_landmark_symbols():
    assert payload_genes({}, 7) == gene_symbols(7)


def test_a_single_covered_sample_does_not_divide_by_zero():
    factors = np.random.default_rng(1).normal(size=(30, 3))
    samples = [f"S{index}" for index in range(30)]

    modality = omics_anndata(
        np.random.default_rng(0), "methylation", samples, factors, n_covered=1, feature_names=gene_symbols(6)
    )

    assert np.isfinite(modality.X).all()
