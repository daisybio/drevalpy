"""Randomized-dataset generation used by the feature-importance tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from drevalpy.data import synthetic
from drevalpy.errors import InvalidInputError
from drevalpy.execution._randomization import randomization
from drevalpy.models import ModelSpec
from drevalpy.types.enums import RandomizationMode, RandomizationType
from drevalpy.types.randomization import Randomization


@dataclass
class _StubConfig:
    samples: list[str] = field(default_factory=list)
    drugs: list[str] = field(default_factory=list)

    def featurizers(self) -> dict[str, SimpleNamespace]:
        return {
            "sample": SimpleNamespace(views=lambda: list(self.samples)),
            "drug": SimpleNamespace(views=lambda: list(self.drugs)),
        }


class _StubDataset:
    def __init__(self, missing: tuple[str, ...] = (), unrandomizable: tuple[str, ...] = ()) -> None:
        self.missing = missing
        self.unrandomizable = unrandomizable
        self.calls: list[tuple[list[str], Randomization]] = []
        self.tag = "dataset"
        self.randomization: Randomization | None = None

    def with_randomization(self, randomization: Randomization) -> _StubDataset:
        views = list(randomization.views)
        self.calls.append((views, randomization))
        for view in views:
            if view in self.missing:
                raise KeyError(f"View '{view}' not found in any storage location of the dataset.")
            if view in self.unrandomizable:
                raise InvalidInputError(f"Cannot randomize uns key '{view}': its payload is a str, not a dict")
        child = _StubDataset()
        child.tag = f"dataset({','.join(views)})"
        child.randomization = randomization
        return child


@pytest.fixture(autouse=True)
def _stub_models_are_their_own_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the stub models below stand in for a ``ModelSpec``."""
    monkeypatch.setattr("drevalpy.execution._randomization.resolve_model", lambda model: model)


def _stub_model(*, samples: list[str] | None = None, drugs: list[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(config=_StubConfig(samples=samples or [], drugs=drugs or []))


@pytest.mark.parametrize(
    ("mode", "model_kwargs", "expected"),
    [
        ("SVRC", {"samples": ["expr", "mut"]}, [["expr"], ["mut"]]),
        ("SVCC", {"samples": ["expr", "mut"]}, [["mut"], ["expr"]]),
        ("SVCC", {"samples": ["a", "b", "c"]}, [["b", "c"], ["a", "c"], ["a", "b"]]),
        ("SVRD", {"drugs": ["fp", "smiles"]}, [["fp"], ["smiles"]]),
        ("SVCD", {"drugs": ["fp", "smiles"]}, [["smiles"], ["fp"]]),
    ],
)
def test_modes_select_the_right_views(mode, model_kwargs, expected) -> None:
    dataset = _StubDataset()
    randomization(_stub_model(**model_kwargs), dataset, [mode])
    assert [views for views, _ in dataset.calls] == expected


@pytest.mark.parametrize("mode", [RandomizationMode.SVRC, "SVRC"])
def test_a_mode_is_a_member_or_its_name(mode: RandomizationMode | str) -> None:
    dataset = _StubDataset()
    randomization(_stub_model(samples=["expr", "mut"]), dataset, [mode])
    assert [views for views, _ in dataset.calls] == [["expr"], ["mut"]]


def test_an_unknown_mode_is_rejected() -> None:
    dataset = _StubDataset()
    with pytest.raises(ValueError, match="'NOPE' is not a valid RandomizationMode"):
        randomization(_stub_model(samples=["expr"]), dataset, ["NOPE"])


def test_returns_one_tagged_dataset_per_test() -> None:
    dataset = _StubDataset()
    model = _stub_model(samples=["expr", "mut"], drugs=["fp"])
    results = randomization(model, dataset, ["SVRC", "SVRD"])
    assert [result.tag for result in results] == ["dataset(expr)", "dataset(mut)", "dataset(fp)"]
    assert [test.key for _, test in dataset.calls] == [("SVRC", "expr"), ("SVRC", "mut"), ("SVRD", "fp")]
    assert randomization(model, _StubDataset(), []) == []


def test_the_randomization_is_complete_when_the_dataset_is_made() -> None:
    dataset = _StubDataset()
    result = randomization(_stub_model(samples=["expr"]), dataset, ["SVRC"])
    test = result[0].randomization
    assert test is not None
    assert (test.root_seed, test.type, test.views) == (42, RandomizationType.PERMUTATION, ("expr",))
    assert isinstance(test.effective_seed, int)
    assert test.label == "SVRC (expr)"

    dataset = _StubDataset()
    randomization(_stub_model(samples=["expr"]), dataset, ["SVRC"], randomization_type="invariant", seed=7)
    assert dataset.calls[0][1].type is RandomizationType.INVARIANT
    assert dataset.calls[0][1].root_seed == 7


def test_the_effective_seeds_are_the_recorded_ones() -> None:
    dataset = _StubDataset()
    randomization(_stub_model(samples=["expr", "mut"]), dataset, ["SVRC"], seed=7)
    # They seed the shuffles, so they must not move.
    assert [test.effective_seed for _, test in dataset.calls] == [3218448106, 563112600]


def test_effective_seeds_are_stable_distinct_and_order_independent() -> None:
    def seeds(views: list[str]) -> dict[str, int]:
        dataset = _StubDataset()
        randomization(_stub_model(samples=views), dataset, ["SVRC"], seed=7)
        return {test.view: test.effective_seed for _, test in dataset.calls}

    forward = seeds(["expr", "mut"])
    assert forward == seeds(["expr", "mut"]) == seeds(["mut", "expr"])
    assert len(set(forward.values())) == 2


def test_missing_view_and_empty_complement_are_skipped_with_warnings(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="drevalpy.execution._randomization"):
        results = randomization(
            _stub_model(samples=["expr"], drugs=["fp"]), _StubDataset(missing=("fp",)), ["SVRC", "SVRD"]
        )
        assert [result.randomization.key for result in results] == [("SVRC", "expr")]
        assert "Skipping the SVRD randomization test of 'fp'" in caplog.text

        results = randomization(_stub_model(samples=["expr"], drugs=["fp", "smiles"]), _StubDataset(), ["SVCC", "SVCD"])
    assert [result.randomization.key for result in results] == [("SVCD", "fp"), ("SVCD", "smiles")]
    assert "Skipping the SVCC randomization test of 'expr': no other view to randomize" in caplog.text


def test_a_view_that_cannot_be_randomized_skips_its_test_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    dataset = _StubDataset(unrandomizable=("fp",))
    with caplog.at_level("WARNING", logger="drevalpy.execution._randomization"):
        results = randomization(_stub_model(samples=["expr"], drugs=["fp"]), dataset, ["SVRC", "SVRD"])

    assert [result.randomization.key for result in results] == [("SVRC", "expr")]
    assert "Skipping the SVRD randomization test of 'fp': Cannot randomize uns key 'fp'" in caplog.text


def test_real_model_config_views_and_real_dataset(synthetic_dataset, caplog: pytest.LogCaptureFixture) -> None:
    spec = ModelSpec.from_name("ElasticNet")
    stub = _StubDataset()
    randomization(spec, stub, ["SVRC", "SVRD"])
    assert [views for views, _ in stub.calls] == [["gene_expression"], ["morgan_fingerprint"]]

    results = randomization(spec, synthetic_dataset, ["SVRC"], seed=0)
    assert [ds.randomization.key for ds in results] == [("SVRC", "gene_expression")]
    assert results[0] is not synthetic_dataset
    assert synthetic_dataset.randomization is None
    test = results[0].randomization
    assert (test.root_seed, test.views) == (0, ("gene_expression",))

    with caplog.at_level("WARNING", logger="drevalpy.execution._randomization"):
        bare = synthetic(n_samples=6, n_drugs=2, n_tissues=2)
        assert randomization(spec, bare, ["SVRD", "SVCD", "SVCC"]) == []
    assert "'morgan_fingerprint'" in caplog.text


class TestArgumentForms:
    """``randomization`` takes the model and dataset forms ``run`` takes."""

    pytestmark = pytest.mark.slow

    def test_a_zoo_name_and_a_dataset_name_give_the_datasets_of_the_spec_and_the_dataset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.undo()  # the real resolver, not the autouse stand-in
        dataset = synthetic()
        monkeypatch.setattr("drevalpy.data._resolve.load", lambda name: dataset)

        by_name = randomization("ElasticNet", "TOY", ["SVRC"])
        by_object = randomization(ModelSpec.from_name("ElasticNet"), dataset, ["SVRC"])

        assert [d.randomization for d in by_name] == [d.randomization for d in by_object] != []


@pytest.mark.parametrize("model", ["PharmaFormer", "PaccMann"])
def test_a_model_computing_from_the_smiles_has_no_drug_view_to_randomize(synthetic_dataset, model: str) -> None:
    assert "bpe_smiles" in synthetic_dataset.mdata.mod["response"].varm

    assert randomization(ModelSpec.from_name(model), synthetic_dataset, ["SVRD", "SVCD"]) == []
