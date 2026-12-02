"""Literature package boundary, facade names, lifecycle ownership and frozen reference metadata."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from drevalpy.models import ModelSpec
from drevalpy.models.config import ModelConfig
from drevalpy.registry._component import LiteratureReference
from drevalpy.registry.predictor import get as get_predictor
from drevalpy.registry.predictor import predictor_registry

REPO_ROOT = Path(__file__).resolve().parents[4]
PREDICTORS_ROOT = REPO_ROOT / "src" / "drevalpy" / "components" / "predictors"
LITERATURE_ROOT = PREDICTORS_ROOT / "literature"

LITERATURE_FACTORY_NAMES = [
    "DIPK",
    "MOLIR",
    "SuperFELTR",
    "PharmaFormer",
    "Precily",
    "SRMF",
    "SimpleNeuralNetwork",
    "MultiViewNeuralNetwork",
    "SparseGO",
    "EnsembleMF",
    "PaccMann",
    "SingleDrugMorgoth",
]

#: The literature packages: one directory per predictor module below ``literature/``.
LITERATURE_PACKAGES = tuple(sorted(path.parent.name for path in LITERATURE_ROOT.glob("*/predictor.py")))

LIFECYCLE_METHODS = ("_fit", "_predict")


def _python_files_under(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if path.is_file())


def _defined_lifecycle_methods(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    defined_methods: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined_methods.add(item.name)
    return defined_methods


#: MOLIR and SuperFELTR inherit the lifecycle from the shared per-drug omics shell and its single-drug base;
#: SingleDrugMorgoth inherits ``_predict`` from the single-drug base.
SHARED_LIFECYCLE_OWNERS = (LITERATURE_ROOT / "_omics.py", PREDICTORS_ROOT / "abstract" / "single_drug.py")
SHELL_PACKAGES = frozenset({"molir", "superfeltr", "morgoth"})


@pytest.mark.parametrize("package", LITERATURE_PACKAGES)
def test_literature_predictor_modules_own_lifecycle(package: str) -> None:
    predictor_path = LITERATURE_ROOT / package / "predictor.py"
    assert predictor_path.is_file()
    defined_methods = _defined_lifecycle_methods(predictor_path)
    if package in SHELL_PACKAGES:
        for owner in SHARED_LIFECYCLE_OWNERS:
            defined_methods |= _defined_lifecycle_methods(owner)
    missing = [name for name in LIFECYCLE_METHODS if name not in defined_methods]
    assert not missing, f"{predictor_path} missing lifecycle methods: {missing}"


def test_literature_predictor_lazy_package_import() -> None:
    precily_module = "drevalpy.components.predictors.literature.precily.predictor"
    saved = sys.modules.pop(precily_module, None)
    try:
        cls = get_predictor("dipk")
        assert cls.__name__ == "DIPKPredictor"
        assert precily_module not in sys.modules
    finally:
        if saved is not None:
            sys.modules[precily_module] = saved


@pytest.mark.parametrize("name", LITERATURE_FACTORY_NAMES)
def test_literature_factory_entries_are_native_facades_sharing_the_zoo_name(name: str) -> None:
    spec = ModelSpec.from_name(name)
    config = spec.config
    assert isinstance(config, ModelConfig)
    assert spec.name == name


def _reference(name: str) -> LiteratureReference:
    return get_predictor(name).reference


#: Registry name to the published DOI each literature predictor records.
DOIS = {
    "precily": "10.1038/s41467-022-33291-z",
    "srmf": "10.1186/s12885-017-3500-5",
    "molir": "10.1186/s12859-023-05166-7",
    "superfeltr": "10.1186/s12859-023-05166-7",
    "pharmaFormer": "10.1038/s41698-025-01082-6",
    "dipk": "10.1093/bib/bbae153",
    "sparsego": "10.1016/j.ebiom.2023.104767",
    "ensembleMF": "10.1038/s41467-026-72903-w",
    "paccMann": "10.1021/acs.molpharmaceut.9b00520",
    "singleDrugMorgoth": "10.1039/D5DD00284B",
}

#: Every registered predictor that cites a publication.
REFERENCED = tuple(name for name, cls in predictor_registry.items() if cls.reference is not None)
ALL_REFERENCES = tuple(pytest.param(_reference(name), id=name) for name in REFERENCED)


def test_every_literature_package_registers_a_referenced_predictor_and_none_is_missing() -> None:
    assert set(REFERENCED) == set(DOIS)
    assert len(REFERENCED) == len(LITERATURE_PACKAGES)


@pytest.mark.parametrize("reference", ALL_REFERENCES)
def test_every_reference_has_a_github_repository_and_citation_text(reference: LiteratureReference) -> None:
    assert isinstance(reference, LiteratureReference)
    assert reference.repo_url.startswith("https://github.com/")
    assert reference.citation_text


def test_every_reference_records_a_concrete_model_specific_deviation() -> None:
    deviations = [param.values[0].deviations for param in ALL_REFERENCES]

    assert all(len(note.split()) >= 12 for note in deviations)
    assert len(set(deviations)) == len(deviations)
    assert all("may differ" not in note for note in deviations)


@pytest.mark.parametrize("name", REFERENCED)
def test_every_reference_records_its_published_doi(name: str) -> None:
    assert _reference(name).citation_doi == DOIS[name]


@pytest.mark.parametrize(
    ("reference", "cited"),
    [
        pytest.param(_reference("molir"), ("MOLI", "10.1093/bioinformatics/btz318"), id="molir"),
        pytest.param(_reference("superfeltr"), ("Super.FELT", "10.1186/s12859-021-04146-z"), id="superfeltr"),
    ],
)
def test_benchmark_doi_references_name_the_original_model_in_the_citation(
    reference: LiteratureReference, cited: tuple[str, str]
) -> None:
    assert all(part in reference.citation_text for part in cited)


def test_repo_urls_are_unique_and_references_immutable() -> None:
    urls = [param.values[0].repo_url for param in ALL_REFERENCES]

    assert len(set(urls)) == len(urls)
    with pytest.raises(AttributeError):
        _reference("dipk").repo_url = "https://example.invalid"
