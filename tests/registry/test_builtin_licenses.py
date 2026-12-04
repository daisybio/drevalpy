"""Pins the accelerator level and the licenses every built-in component declares.

The license values were read from each upstream repository's license file and each artifact's
source. Changing one here should come with a source for the new value.
"""

from __future__ import annotations

from drevalpy.registry._component import component_license
from drevalpy.registry.featurizer import featurizer_registries
from drevalpy.registry.predictor import predictor_registry
from drevalpy.types.enums import Accelerator

_OPTIONAL = {
    ("predictor", "dipk"),
    ("predictor", "drugGNN"),
    ("predictor", "ensembleMF"),
    ("predictor", "neuralNetwork"),
    ("predictor", "paccMann"),
    ("predictor", "pharmaFormer"),
    ("predictor", "precily"),
    ("predictor", "sparsego"),
    ("sample", "aeGeneExpression"),
    ("sample", "dipkGeneExpression"),
}

_CODE_LICENSES = {
    ("predictor", "dipk"): "NOASSERTION",
    ("predictor", "ensembleMF"): "MIT",
    ("predictor", "molir"): "GPL-3.0-only",
    ("predictor", "paccMann"): "MIT",
    ("predictor", "pharmaFormer"): "Apache-2.0",
    ("predictor", "precily"): "NOASSERTION",
    # morgoth has no license file; its setup.py declares the MIT classifier.
    ("predictor", "singleDrugMorgoth"): "MIT",
    ("predictor", "sparsego"): "NOASSERTION",
    ("predictor", "srmf"): "NOASSERTION",
    ("predictor", "superfeltr"): "NOASSERTION",
    ("drug", "bpePharmaformer"): "Apache-2.0",
}

_ARTIFACT_LICENSES = {
    ("drug", "chemberta"): "MIT",
    ("drug", "molgnet"): "NOASSERTION",
    ("drug", "molgnetPooled"): "NOASSERTION",
    ("drug", "smilesvec"): "MIT",
    ("sample", "bionic"): "NOASSERTION",
    ("sample", "pathways"): "CC-BY-4.0 AND LicenseRef-KEGG AND LicenseRef-BioCarta",
}


def _builtins() -> dict[tuple[str, str], type]:
    components = {("predictor", name): predictor_registry.get(name) for name in predictor_registry.names()}
    for side, registry in featurizer_registries.items():
        components.update({(str(side), name): registry.get(name) for name in registry.names()})
    return components


_BUILTINS = _builtins()


def test_builtin_accelerator_levels() -> None:
    assert {key: cls.accelerator for key, cls in _BUILTINS.items()} == {
        key: Accelerator.OPTIONAL if key in _OPTIONAL else Accelerator.NONE for key in _BUILTINS
    }


def test_builtin_licenses() -> None:
    assert {key: component_license(cls) for key, cls in _BUILTINS.items()} == {
        key: _CODE_LICENSES.get(key, "MIT") for key in _BUILTINS
    }
    assert {key: cls.artifact_license for key, cls in _BUILTINS.items()} == {
        key: _ARTIFACT_LICENSES.get(key) for key in _BUILTINS
    }


def test_every_pinned_component_is_a_builtin() -> None:
    assert set(_OPTIONAL) | set(_CODE_LICENSES) | set(_ARTIFACT_LICENSES) <= set(_BUILTINS)


def test_every_builtin_with_a_reference_declares_its_license() -> None:
    assert {key for key, cls in _BUILTINS.items() if cls.reference is not None} == set(_CODE_LICENSES)
