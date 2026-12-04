"""``FeaturizerConfig``: accepted spellings, the tree rules, the checks against the registered class, and leaf kwargs.

The built-in featurizers are used as they are: what they accept is read from their signatures and
``input_views``, which is what the checks under test do.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from pydantic import ValidationError

from drevalpy.components.featurizers.sample.landmark import LandmarkGenesFeaturizer
from drevalpy.models.config import FeaturizerConfig, from_dict, from_recipe
from drevalpy.models.config.featurizer import requires_explicit_view
from drevalpy.registry.featurizer import get as get_featurizer
from drevalpy.registry.featurizer import register
from drevalpy.types.data.feature_format import BlockSpec, FeatureFormat
from drevalpy.types.data.feature_source import Side
from tests.models.config._stubs import register_featurizer_stub

SAMPLE = FeaturizerConfig(name="scaledGeneExpression", side="sample")


def _space(cls: type, **defaults: Any) -> dict[str, Any]:
    """The class's own space with some defaults moved, as ``defaults:`` records it."""
    space = cls.get_hyperparameter_space()
    return {key: {**spec, "default": defaults[key]} if key in defaults else spec for key, spec in space.items()}


def _side_of(raw: object) -> str:
    """The side a test featurizer config is used on: the drug side for ``fingerprints``."""
    return "drug" if "fingerprints" in repr(raw) else "sample"


_CANONICAL_CONCAT = {
    "name": "concatFeaturizers",
    "featurizers": [{"name": "view", "view": "gene_expression"}, {"name": "view", "view": "mutations"}],
}
_PCA_SPACE = {"n_components": {"type": "int", "low": 2, "high": 99, "default": 5}}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("scaledGeneExpression", {"name": "scaledGeneExpression"}),
        ("view[gene_expression]", {"name": "view", "view": "gene_expression"}),
        ("view[gene_expression]+view[mutations]", _CANONICAL_CONCAT),
        ({"name": "view", "view": "gene_expression"}, {"name": "view", "view": "gene_expression"}),
        (_CANONICAL_CONCAT, _CANONICAL_CONCAT),
        (
            {
                "name": "concatFeaturizers",
                "featurizers": ["view[gene_expression]", {"name": "view", "view": "mutations"}],
            },
            _CANONICAL_CONCAT,
        ),
        (
            {"name": "scaledGeneExpression", "options": {"gene_list": "landmark_genes"}},
            {"name": "scaledGeneExpression", "options": {"gene_list": "landmark_genes"}},
        ),
        (
            {"name": "fingerprints", "defaults": {"n_bits": 512}},
            {
                "name": "fingerprints",
                "hyperparameter_space": _space(get_featurizer("fingerprints", "drug"), n_bits=512),
            },
        ),
        (
            {"name": "pca", "view": "methylation", "hyperparameter_space": _PCA_SPACE, "defaults": {"n_components": 8}},
            {
                "name": "pca",
                "view": "methylation",
                "hyperparameter_space": {"n_components": {**_PCA_SPACE["n_components"], "default": 8}},
            },
        ),
        (
            {"name": "landmarkGenes", "options": {"arcsinh": False}, "defaults": {"standardize": False}},
            {
                "name": "landmarkGenes",
                "options": {"arcsinh": False},
                "hyperparameter_space": _space(get_featurizer("landmarkGenes", "sample"), standardize=False),
            },
        ),
    ],
    ids=[
        "name",
        "name-view",
        "plus-recipe",
        "canonical",
        "canonical-concat",
        "concat-children-as-recipes",
        "options",
        "defaults",
        "defaults-in-declared-space",
        "options-and-defaults",
    ],
)
def test_accepted_featurizer_spellings_validate_to_the_canonical_config(raw: object, expected: dict) -> None:
    side = _side_of(raw)
    config = FeaturizerConfig.parse(raw, side)

    assert config == FeaturizerConfig.model_validate(_sided(expected, side))
    assert {leaf.side for leaf in config.leaves()} == {side}


def _sided(fields: dict, side: str) -> dict:
    """*fields* with ``side`` set on the node and its concat children."""
    sided = {**fields, "side": side}
    if "featurizers" in fields:
        sided["featurizers"] = [_sided(child, side) for child in fields["featurizers"]]
    return sided


def test_a_featurizer_needs_a_side_and_parse_rejects_another_one() -> None:
    with pytest.raises(ValidationError, match="featurizer 'pca' needs a side"):
        FeaturizerConfig.model_validate({"name": "pca", "view": "methylation"})
    assert FeaturizerConfig.model_validate({"name": "pca", "view": "methylation", "side": "sample"}).side == "sample"
    with pytest.raises(ValueError, match="featurizer 'fingerprints' has side 'drug' but is used on the sample side"):
        FeaturizerConfig.parse({"name": "fingerprints", "side": "drug"}, "sample")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (["view[gene_expression]", "view[mutations]"], "A featurizer must be a recipe string or a mapping"),
        (
            {"name": "pca", "view": "methylation", "options": {"n_components": 4}},
            "options of sample featurizer 'pca' name tunable hyperparameters (n_components); "
            "set their value under 'defaults' instead",
        ),
        (
            {"name": "concatFeaturizers", "featurizers": "scaledGeneExpression"},
            "featurizers must be a list when set",
        ),
        ({"name": "concatFeaturizers", "featurizers": [123]}, "A featurizer must be a recipe string or a mapping"),
    ],
    ids=["list-form", "tunable-option", "children-not-a-list", "child-not-a-mapping"],
)
def test_rejected_featurizer_spellings(raw: object, match: str) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        FeaturizerConfig.parse(raw, "sample")


@pytest.mark.parametrize(
    ("name", "view"),
    [("view", "expression"), ("view", "custom_test_view"), ("fingerprints", "morgan_fingerprint")],
    ids=["canonical", "custom-view", "input-view"],
)
def test_views_are_passed_through_unchanged(name, view) -> None:
    side = _side_of(name)
    config = FeaturizerConfig.parse({"name": name, "view": view}, side)
    assert config.view == view
    assert FeaturizerConfig.parse(f"{name}[{view}]", side) == config


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("view", "requires an explicit view"),
        ("pca", "requires an explicit view"),
        ({"name": "pca"}, "requires an explicit view"),
        ({"name": "pca", "view": "  "}, "view must be a non-empty string"),
        (
            {"name": "view", "options": {"view": "gene_expression"}},
            "takes 'view' as a key next to 'name', not under 'options'; write {name: view, view: gene_expression}",
        ),
    ],
    ids=["view", "pca", "missing", "blank", "view-under-options"],
)
def test_view_parametric_featurizer_without_a_usable_view_is_rejected(raw, match) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        FeaturizerConfig.parse(raw, "sample")


def test_view_validation() -> None:
    with pytest.raises(ValidationError, match="view must be a non-empty string when set"):
        FeaturizerConfig(name="denseSample", side="sample", view="   ")
    assert FeaturizerConfig(name="denseSample", side="sample", view="gene_expression").view == "gene_expression"
    with pytest.raises(ValidationError):
        FeaturizerConfig(name="landmarkGenes", side="sample", views=["gene_expression"])  # type: ignore[call-arg]


def test_featurizer_config_has_no_registry_field() -> None:
    with pytest.raises(ValidationError):
        FeaturizerConfig.parse({"name": "scaledGeneExpression", "registry": "drug"}, "sample")


class TestFeaturizerTreeValidation:
    """The concat node alone holds children; both sides, and a slot's leaves, must stay consistent."""

    @pytest.mark.parametrize("children", [None, ()], ids=["no-children", "empty-children"])
    def test_concat_needs_children(self, children) -> None:
        with pytest.raises(ValidationError, match="concatFeaturizers requires a non-empty featurizers list"):
            FeaturizerConfig(name="concatFeaturizers", side="sample", featurizers=children)

    def test_concat_cannot_hold_a_featurizer_of_the_other_side(self) -> None:
        drug_child = FeaturizerConfig(name="fingerprints", side="drug")

        with pytest.raises(
            ValidationError,
            match=r"concatFeaturizers on the sample side cannot hold featurizers of the other side: \['fingerprints'\]",
        ):
            FeaturizerConfig(name="concatFeaturizers", side="sample", featurizers=(SAMPLE, drug_child))

    def test_only_concat_accepts_nested_featurizers(self) -> None:
        with pytest.raises(ValidationError, match="Featurizer 'pca' does not accept nested featurizers"):
            FeaturizerConfig(name="pca", side="sample", view="methylation", featurizers=(SAMPLE,))

    def test_a_selector_may_appear_once_per_slot_even_when_nested(self) -> None:
        inner = FeaturizerConfig.parse("pca[methylation]+scaledGeneExpression", "sample")

        with pytest.raises(ValidationError, match=r"Duplicate featurizer selector 'pca\[methylation\]'"):
            FeaturizerConfig(
                name="concatFeaturizers",
                side="sample",
                featurizers=(inner, FeaturizerConfig(name="pca", side="sample", view="methylation")),
            )

    def test_the_same_featurizer_on_different_views_is_not_a_duplicate(self) -> None:
        config = FeaturizerConfig.parse("pca[methylation]+pca[gene_expression]", "sample")

        assert [leaf.selector for leaf in config.leaves()] == ["pca[methylation]", "pca[gene_expression]"]

    def test_a_value_that_is_neither_a_mapping_nor_a_recipe_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="A featurizer must be a recipe string or a mapping"):
            FeaturizerConfig.model_validate(42)

    def test_an_existing_config_validates_to_itself(self) -> None:
        assert FeaturizerConfig.model_validate(SAMPLE) == SAMPLE

    def test_parse_rejects_a_config_of_the_other_side(self) -> None:
        with pytest.raises(
            ValueError, match="featurizer 'scaledGeneExpression' has side 'sample' but is used on the drug side"
        ):
            FeaturizerConfig.parse(SAMPLE, "drug")

    def test_parse_returns_a_config_of_the_right_side_unchanged(self) -> None:
        assert FeaturizerConfig.parse(SAMPLE, "sample") is SAMPLE


def test_concat_children_are_tuple_not_list() -> None:
    config = FeaturizerConfig.parse("scaledGeneExpression+pca[methylation]", "sample")

    assert config.name == "concatFeaturizers"
    assert isinstance(config.featurizers, tuple)
    assert config.featurizers[1].name == "pca"
    assert isinstance(config.model_dump(mode="json")["featurizers"], list)
    with pytest.raises(TypeError):
        config.featurizers[0] = FeaturizerConfig(name="view", side="sample", view="expression")  # type: ignore[index]


class TestFeaturizerCreateInstance:
    def test_a_leaf_gets_its_view_and_the_given_hyperparameters(self) -> None:
        config = FeaturizerConfig.parse("pca[methylation]", "sample")

        instance = config.create_instance({"n_components": 3})

        assert type(instance) is config.featurizer_class
        assert (instance._view, instance._n_components) == ("methylation", 3)

    def test_an_explicit_view_wins_over_the_configured_one(self) -> None:
        config = FeaturizerConfig.parse("pca[methylation]", "sample")

        assert config.create_instance({"view": "gene_expression"})._view == "gene_expression"

    def test_a_concat_takes_the_children_the_caller_built(self) -> None:
        config = FeaturizerConfig.parse("scaledGeneExpression+pca[methylation]", "sample")
        children = [leaf.create_instance() for leaf in config.leaves()]

        instance = config.create_instance({"featurizers": children})

        assert instance._children == children

    def test_a_concat_does_not_build_its_children_itself(self) -> None:
        config = FeaturizerConfig.parse("scaledGeneExpression+pca[methylation]", "sample")

        with pytest.raises(ValueError, match="non-empty list"):
            config.create_instance()


@pytest.mark.parametrize(
    ("recipe", "match"),
    [
        (
            "scaledGeneExpression[mutations]:fingerprints:randomForest",
            "sample featurizer 'scaledGeneExpression' cannot read the view 'mutations'; valid views: gene_expression",
        ),
        (
            "scaledGeneExpression[mutations]+view[gene_expression]:fingerprints:randomForest",
            "sample featurizer 'scaledGeneExpression' cannot read the view 'mutations'; valid views: gene_expression",
        ),
        (
            "scaledGeneExpression:fingerprints[mutations]:randomForest",
            "drug featurizer 'fingerprints' cannot read the view 'mutations'; valid views: morgan_fingerprint",
        ),
        (
            "landmarkGenes[morgan_fingerprint]:fingerprints:randomForest",
            "sample featurizer 'landmarkGenes' cannot read the view 'morgan_fingerprint'; valid views: gene_expression",
        ),
        ("oneHot[foo]:fingerprints:randomForest", "sample featurizer 'oneHot' takes no view, but 'foo' was given"),
        ("scaledGeneExpression:oneHot[foo]:randomForest", "drug featurizer 'oneHot' takes no view"),
        (
            "molirOmics[mutations]:fingerprints:randomForest",
            "sample featurizer 'molirOmics' takes no view, but 'mutations' was given; remove it. "
            "Its options: gene_lists, n_gene_expression_features",
        ),
        ("constant[x]:fingerprints:randomForest", "sample featurizer 'constant' takes no view"),
    ],
    ids=[
        "sample-view-not-an-input",
        "inside-a-concat",
        "drug-featurizer-with-a-sample-view",
        "sample-featurizer-with-a-drug-view",
        "id-only-sample",
        "id-only-drug",
        "several-input-views",
        "no-constructor",
    ],
)
def test_a_view_the_featurizer_cannot_read_fails_when_the_recipe_is_read(recipe: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        from_recipe(recipe)


def test_the_error_of_a_view_a_featurizer_cannot_read_points_to_the_view_featurizer() -> None:
    with pytest.raises(ValueError, match="use the 'view' featurizer"):
        from_recipe("scaledGeneExpression[mutations]:fingerprints:randomForest")


@pytest.mark.parametrize(
    ("raw", "side"),
    [
        ("scaledGeneExpression[gene_expression]", "sample"),
        ("fingerprints[morgan_fingerprint]", "drug"),
        ("view[anything_the_dataset_has]", "sample"),
        ("view[anything_the_dataset_has]", "drug"),
        ("pca[methylation]", "sample"),
        ("view[mutations]+pca[methylation]", "sample"),
        ("landmarkGenes[gene_expression]", "sample"),
    ],
)
def test_a_view_the_featurizer_reads_is_accepted(raw: str, side: str) -> None:
    assert FeaturizerConfig.parse(raw, side).views()


@pytest.mark.parametrize("side", ["sample", "drug"])
def test_concatenation_takes_no_view(side: str) -> None:
    raw = {"name": "concatFeaturizers", "view": "mutations", "featurizers": ["view[a]"]}
    with pytest.raises(ValueError, match="concatFeaturizers' takes no view"):
        FeaturizerConfig.parse(raw, side)


@pytest.mark.parametrize(
    ("raw", "side", "match"),
    [
        (
            {"name": "scaledGeneExpression", "options": {"gene_lst": "landmark_genes"}},
            "sample",
            "options of sample featurizer 'scaledGeneExpression' name unknown keys (gene_lst); "
            "valid keys: gene_list, transform",
        ),
        (
            {"name": "fingerprints", "options": {"n_bit": 512}},
            "drug",
            "options of drug featurizer 'fingerprints' name unknown keys (n_bit); valid keys: ",
        ),
        ({"name": "oneHot", "options": {"x": 1}}, "drug", "name unknown keys (x); valid keys: none"),
        (
            {"name": "scaledGeneExpression", "options": {"view": "mutations"}},
            "sample",
            "takes 'view' as a key next to 'name', not under 'options'; "
            "write {name: scaledGeneExpression, view: mutations}",
        ),
        (
            {
                "name": "scaledGeneExpression",
                "hyperparameter_space": {
                    "transfrm": {"type": "categorical", "choices": ["arcsinh"], "default": "arcsinh"}
                },
            },
            "sample",
            "hyperparameter_space of sample featurizer 'scaledGeneExpression' name unknown keys (transfrm); "
            "valid keys: gene_list, transform",
        ),
    ],
    ids=["typo", "one-of-several", "no-options-at-all", "view-under-options", "space-key"],
)
def test_an_option_the_constructor_lacks_is_rejected_with_the_valid_keys(raw: dict, side: str, match: str) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        FeaturizerConfig.parse(raw, side)


def test_an_unknown_option_fails_through_the_model_mapping_too() -> None:
    payload = {
        "sample_featurizer": {"name": "scaledGeneExpression", "options": {"gene_lst": "landmark_genes"}},
        "drug_featurizer": "fingerprints",
        "predictor": "randomForest",
    }
    with pytest.raises(ValueError, match="sample_featurizer: options of sample featurizer 'scaledGeneExpression'"):
        from_dict(payload)


def test_a_constructor_with_keyword_arguments_accepts_any_option() -> None:
    @register("kwargsFeaturizer", side=Side.SAMPLE, description="Takes any option.")
    class _KwargsFeaturizer(LandmarkGenesFeaturizer):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)

    config = FeaturizerConfig.parse({"name": "kwargsFeaturizer", "options": {"anything": 1}}, "sample")
    assert config.options == {"anything": 1}


def test_options_that_are_constructor_parameters_are_accepted() -> None:
    config = FeaturizerConfig.parse(
        {"name": "scaledGeneExpression", "options": {"gene_list": "landmark_genes", "transform": "rank"}}, "sample"
    )
    assert config.options == {"gene_list": "landmark_genes", "transform": "rank"}


def test_selector_uses_view_brackets() -> None:
    assert FeaturizerConfig(name="pca", side="sample", view="gene_expression").selector == "pca[gene_expression]"
    assert FeaturizerConfig(name="view", side="sample", view="mutations").selector == "view[mutations]"
    assert FeaturizerConfig(name="landmarkGenes", side="sample").selector == "landmarkGenes"
    assert FeaturizerConfig(name="fingerprints", side="drug").selector == "fingerprints"


def test_explicit_view_requirement() -> None:
    assert requires_explicit_view(get_featurizer("view", Side.SAMPLE))
    assert requires_explicit_view(get_featurizer("pca", Side.SAMPLE))
    assert not requires_explicit_view(get_featurizer("landmarkGenes", Side.SAMPLE))


@pytest.mark.parametrize(
    ("leaf", "key", "expected"),
    [
        (
            FeaturizerConfig.parse(
                {"name": "pca", "view": "gene_expression", "defaults": {"n_components": 16}}, "sample"
            ),
            "n_components",
            16,
        ),
        (
            FeaturizerConfig(
                name="pca",
                side="sample",
                view="gene_expression",
                hyperparameter_space={"n_components": {"type": "int", "low": 2, "high": 4, "default": 3}},
            ),
            "n_components",
            3,
        ),
    ],
    ids=["defaults-over-registry", "declared-space-over-registry"],
)
def test_leaf_kwargs_precedence(leaf, key, expected) -> None:
    assert leaf.leaf_kwargs()[key] == expected


def test_a_declared_empty_space_tunes_nothing_and_takes_no_class_defaults() -> None:
    leaf = FeaturizerConfig(name="pca", side="sample", view="gene_expression", hyperparameter_space={})

    assert leaf.effective_space == {}
    assert leaf.leaf_kwargs() == {"view": "gene_expression"}


@pytest.mark.parametrize("name", ["oneHot", "constant"])
def test_id_only_featurizers_read_no_views(name: str) -> None:
    assert FeaturizerConfig.parse(name, "sample").views() == FeaturizerConfig.parse(name, "drug").views() == []


@pytest.mark.parametrize(
    ("featurizer", "views"),
    [
        (FeaturizerConfig.parse("view[mutations]+pca[methylation]", "sample"), ["mutations", "methylation"]),
        (FeaturizerConfig.parse("landmarkGenes", "sample"), ["gene_expression"]),
        (
            FeaturizerConfig.parse("molirOmics", "sample"),
            ["gene_expression", "mutations", "copy_number_variation_gistic"],
        ),
        (
            FeaturizerConfig.parse("superfeltrOmics", "sample"),
            ["gene_expression", "mutations", "copy_number_variation_gistic"],
        ),
        (
            FeaturizerConfig.parse({"name": "sparsegoOntology", "defaults": {"input_type": "expression"}}, "sample"),
            ["gene_expression"],
        ),
        (
            FeaturizerConfig.parse({"name": "sparsegoOntology", "defaults": {"input_type": "mutations"}}, "sample"),
            ["mutations"],
        ),
        (FeaturizerConfig.parse("tissue", "sample"), []),
        (FeaturizerConfig(name="view", side="sample", view="proteomics"), ["proteomics"]),
    ],
    ids=[
        "brackets",
        "landmark",
        "molir",
        "superfeltr",
        "sparsego-expression",
        "sparsego-mutations",
        "tissue",
        "view-override",
    ],
)
def test_sample_views(featurizer, views) -> None:
    assert featurizer.views() == views


def test_drug_views() -> None:
    assert FeaturizerConfig.parse("fingerprints", "drug").views() == ["morgan_fingerprint"]
    assert FeaturizerConfig.parse("view[drug_chemberta_embeddings]", "drug").views() == ["drug_chemberta_embeddings"]


def test_builtin_featurizer_declares_output_block_specs() -> None:
    from drevalpy.components.featurizers.drug.fingerprints import FingerprintsFeaturizer

    assert FingerprintsFeaturizer.output_blocks({}) == (BlockSpec("fingerprints", FeatureFormat.NUMERIC_MATRIX),)


def test_view_fallback_emits_named_block() -> None:
    register_featurizer_stub("viewCell", side="sample")

    config = FeaturizerConfig(name="viewCell", side="sample", view="gene_expression")

    assert config.output_blocks() == (BlockSpec("gene_expression", FeatureFormat.NUMERIC_MATRIX),)


def test_declared_output_block_specs_win() -> None:
    register_featurizer_stub(
        "declaredDrug",
        side="drug",
        output_block_specs=(BlockSpec("fingerprints", FeatureFormat.NUMERIC_MATRIX),),
    )

    config = FeaturizerConfig(name="declaredDrug", side="drug", view="ignored")

    assert config.output_blocks() == (BlockSpec("fingerprints", FeatureFormat.NUMERIC_MATRIX),)


def test_nested_concat_flattens_child_blocks() -> None:
    register_featurizer_stub("denseSample", side="sample")

    config = FeaturizerConfig.parse(
        {
            "name": "concatFeaturizers",
            "featurizers": [
                {"name": "denseSample", "view": "gene_expression"},
                {
                    "name": "concatFeaturizers",
                    "featurizers": [
                        {"name": "denseSample", "view": "mutations"},
                    ],
                },
            ],
        },
        "sample",
    )
    assert config.output_blocks() == (
        BlockSpec("gene_expression", FeatureFormat.NUMERIC_MATRIX),
        BlockSpec("mutations", FeatureFormat.NUMERIC_MATRIX),
    )


def test_sparsego_expression_and_mutations_block_names() -> None:
    for default, block in (("expression", "gene_expression"), ("mutations", "mutations")):
        config = FeaturizerConfig(
            name="sparsegoOntology",
            side="sample",
            hyperparameter_space={
                "input_type": {"type": "categorical", "choices": ["expression", "mutations"], "default": default}
            },
        )
        assert config.output_blocks() == (BlockSpec(block, FeatureFormat.NUMERIC_MATRIX),)
