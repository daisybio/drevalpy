"""Portable file names and trusted torch payload io."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch

from drevalpy._utils.filenames import safe_filename, unique_safe_filenames
from drevalpy._utils.torch_io import load_state_dict, save_torch_payload


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ElasticNet", "ElasticNet"),
        ("pca[gene_expression]:fingerprints:ridge", "pca[gene_expression]_fingerprints_ridge"),
        ('a<b>c"d/e\\f|g?h*i', "a_b_c_d_e_f_g_h_i"),
        ("tab\there", "tab_here"),
        ("trailing. ", "trailing"),
        ("...", "_"),
    ],
)
def test_safe_filename(name: str, expected: str) -> None:
    assert safe_filename(name) == expected


def test_unique_safe_filenames_suffixes_collisions_case_insensitively() -> None:
    assert unique_safe_filenames(["a:b", "a_b", "A_B", "c"]) == {"a:b": "a_b", "a_b": "a_b-2", "A_B": "A_B-3", "c": "c"}


def test_a_saved_state_dict_loads_back(tmp_path: Path) -> None:
    state = {"layer.weight": torch.tensor([1.0, 2.0])}
    save_torch_payload(state, tmp_path / "model.pt")
    assert torch.equal(load_state_dict(tmp_path / "model.pt")["layer.weight"], state["layer.weight"])


def test_non_mapping_payload_is_rejected(tmp_path: Path) -> None:
    save_torch_payload(torch.tensor([1.0, 2.0]), tmp_path / "tensor.pt")
    with pytest.raises(TypeError, match="state dict mapping"):
        load_state_dict(tmp_path / "tensor.pt")


@pytest.mark.parametrize("as_str", [False, True])
def test_load_state_dict_from_path_and_map_location(tmp_path: Path, as_str: bool) -> None:
    path = tmp_path / "model.pt"
    state = {"layer.bias": torch.tensor([0.5])}
    save_torch_payload(state, path)
    loaded = load_state_dict(str(path) if as_str else path, map_location="cpu")
    assert torch.equal(loaded["layer.bias"], state["layer.bias"])
    assert loaded["layer.bias"].device.type == "cpu"


def test_load_state_dict_rejects_an_invalid_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    path.write_bytes(b"not-a-torch-checkpoint")
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        load_state_dict(path)
