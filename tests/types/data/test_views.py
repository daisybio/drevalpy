"""Public view names and the stored MuData modality names behind them."""

from __future__ import annotations

import pytest

from drevalpy.types.data.views import find_view, public_view_name, stored_view_name


class TestStoredViewName:
    @pytest.mark.parametrize(
        ("view", "expected"),
        [
            pytest.param("gene_expression", "gene_expression", id="identity"),
            pytest.param("copy_number_variation_gistic", "copy_number_variation", id="suffixed-name"),
        ],
    )
    def test_public_names_map_to_stored_names(self, view, expected):
        assert stored_view_name(view) == expected


class TestPublicViewName:
    @pytest.mark.parametrize(
        ("stored", "expected"),
        [
            pytest.param("copy_number_variation", "copy_number_variation_gistic", id="renamed"),
            pytest.param("methylation", "methylation", id="identity"),
        ],
    )
    def test_stored_names_map_back_to_public_names(self, stored, expected):
        assert public_view_name(stored) == expected


class TestFindView:
    @pytest.mark.parametrize(
        ("available", "expected"),
        [
            pytest.param({"copy_number_variation"}, "copy_number_variation", id="stored-name"),
            pytest.param({"copy_number_variation_gistic"}, "copy_number_variation_gistic", id="public-name"),
            pytest.param(
                {"copy_number_variation", "copy_number_variation_gistic"},
                "copy_number_variation_gistic",
                id="public-name-wins",
            ),
            pytest.param({"gene_expression"}, None, id="absent"),
        ],
    )
    def test_either_stored_generation_is_found(self, available, expected):
        assert find_view("copy_number_variation_gistic", available) == expected
