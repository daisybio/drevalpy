"""Literature package boundary: lazy imports and the reference every literature predictor records."""

from __future__ import annotations

import sys
from pathlib import Path

from drevalpy.registry.predictor import predictor_registry

LITERATURE_ROOT = Path(__file__).resolve().parents[4] / "src" / "drevalpy" / "components" / "predictors" / "literature"

#: The literature packages: one directory per predictor module below ``literature/``.
LITERATURE_PACKAGES = tuple(sorted(path.parent.name for path in LITERATURE_ROOT.glob("*/predictor.py")))

#: Every registered predictor that cites a publication.
REFERENCES = {name: cls.reference for name, cls in predictor_registry.items() if cls.reference is not None}


def test_literature_predictor_lazy_package_import() -> None:
    precily_module = "drevalpy.components.predictors.literature.precily.predictor"
    saved = sys.modules.pop(precily_module, None)
    try:
        cls = predictor_registry.get("dipk")
        assert cls.__name__ == "DIPKPredictor"
        assert precily_module not in sys.modules
    finally:
        if saved is not None:
            sys.modules[precily_module] = saved


def test_every_literature_package_registers_one_referenced_predictor() -> None:
    assert len(REFERENCES) == len(LITERATURE_PACKAGES)


def test_every_reference_names_its_own_repository_and_a_concrete_deviation() -> None:
    references = list(REFERENCES.values())
    urls = [reference.repo_url for reference in references]
    deviations = [reference.deviations for reference in references]

    assert all(url.startswith("https://github.com/") for url in urls)
    assert len(set(urls)) == len(urls)
    assert all(reference.citation_text for reference in references)
    assert all(reference.citation == f"https://doi.org/{reference.citation_doi}" for reference in references)
    assert all(len(note.split()) >= 12 and "may differ" not in note for note in deviations)
    assert len(set(deviations)) == len(deviations)
