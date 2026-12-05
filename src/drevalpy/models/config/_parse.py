"""The recipe grammar, and the rules every featurizer or predictor mapping follows.

A recipe names a model in one string (``docs/reference/recipes``)::

    model := slot ":" slot ":" predictor | slot ":" predictor | predictor
    slot  := atom ("+" atom)*
    atom  := NAME ("[" VIEW "]")?

Reading a recipe only transcribes it into the mapping a YAML file would spell out (``+`` is a
``concatFeaturizers`` node, brackets a ``view``); names and views are checked when the configs
validate, for every spelling alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pyparsing as pp

from drevalpy.components.featurizers.featurizer import CONCAT
from drevalpy.components.hyperparameter_space import effective_space

if TYPE_CHECKING:
    from pydantic import BaseModel

    from drevalpy.models.config.featurizer import FeaturizerConfig

_NAME = pp.Regex(r"[^\[\]+:\s]+")
#: A view may hold ``+``, so ``view[a+b]`` stays one atom and the error names the unusable view.
_VIEW = pp.Regex(r"[^\[\]:]+")
_ATOM_SEP = "+"
_SLOT_SEP = ":"

_FEATURIZERS = pp.DelimitedList(
    pp.Group(_NAME("name") + pp.Optional(pp.Suppress("[") + _VIEW("view") + pp.Suppress("]"))), delim=_ATOM_SEP
)
_FEATURIZER_RECIPE = _FEATURIZERS + pp.StringEnd()
_SLOT = pp.original_text_for(_FEATURIZERS)
_COLON = pp.Suppress(_SLOT_SEP)
_MODEL_RECIPE = (
    _SLOT("sample") + _COLON + _SLOT("drug") + _COLON + _NAME("predictor")
    | _SLOT("sample") + _COLON + _NAME("predictor")
    | _NAME("predictor")
) + pp.StringEnd()

#: The key a featurizer or predictor mapping accepts besides its fields; folded into ``hyperparameter_space``.
DEFAULTS = "defaults"

_SEE_RECIPES = "see docs/reference/recipes for the accepted spellings"


def expand_featurizer_recipe(token: str) -> dict[str, Any]:
    """Expand a featurizer recipe into its field mapping: one atom, or a concat node over several.

    :param token: Recipe string such as ``"view[gene_expression]+scaledGeneExpression"``.
    :returns: Featurizer field mapping.
    :raises ValueError: If *token* is not a well-formed featurizer recipe.
    """
    try:
        atoms = _FEATURIZER_RECIPE.parse_string(token, parse_all=True)
    except pp.ParseBaseException as exc:
        raise ValueError(
            f"Malformed featurizer recipe {token!r}: atoms must be non-empty and shaped 'name' or 'name[view]', "
            "joined by '+'"
        ) from exc
    fields = [{key: atom[key] for key in ("name", "view") if key in atom} for atom in atoms]
    return fields[0] if len(fields) == 1 else {"name": CONCAT, "featurizers": fields}


def parse_model_recipe(spec: str) -> dict[str, Any]:
    """Read a model recipe into the plain mapping a model config is built from, without any registry lookup.

    :param spec: ``predictor``, ``sample:predictor``, or ``sample:drug:predictor``.
    :returns: ``sample_featurizer``, ``drug_featurizer`` (``None`` when omitted) and ``predictor``.
    :raises ValueError: If *spec* is blank or not a well-formed model recipe.
    """
    if not spec.strip():
        raise ValueError("model recipe must be a non-empty string")
    try:
        parsed = _MODEL_RECIPE.parse_string(spec.strip(), parse_all=True)
    except pp.ParseBaseException as exc:
        raise ValueError(
            f"Malformed model recipe {spec!r}: expected 'predictor', 'sampleFeaturizer:predictor', "
            "or 'sampleFeaturizer:drugFeaturizer:predictor'"
        ) from exc
    sample, drug = parsed.get("sample"), parsed.get("drug")
    return {
        "sample_featurizer": None if sample is None else expand_featurizer_recipe(sample),
        "drug_featurizer": None if drug is None else expand_featurizer_recipe(drug),
        "predictor": parsed["predictor"],
    }


def format_featurizer_recipe(config: FeaturizerConfig) -> str:
    """Write a featurizer tree as a recipe slot, the inverse of :func:`expand_featurizer_recipe`.

    :param config: Featurizer config, possibly a concat node.
    :returns: ``name``, ``name[view]``, or such atoms joined by ``+``.
    """
    return _ATOM_SEP.join(leaf.selector for leaf in config.leaves())


def format_model_recipe(sample: str | None, drug: str | None, predictor: str) -> str:
    """Join recipe slots into the model recipe :func:`parse_model_recipe` reads.

    :param sample: Sample featurizer slot, or ``None``.
    :param drug: Drug featurizer slot, or ``None``.
    :param predictor: Predictor name.
    :returns: Model recipe of one to three colon-separated parts.
    :raises ValueError: If *drug* is set without *sample*: a recipe names its slots left to right.
    """
    if sample is None and drug is not None:
        raise ValueError("sample is required when drug is set")
    return _SLOT_SEP.join(part for part in (sample, drug, predictor) if part is not None)


def component_fields(raw: object, model: type[BaseModel], noun: str, hint: str) -> dict[str, Any]:
    """Return a copy of a featurizer or predictor mapping, rejecting the 1.x spellings and unknown keys.

    :param raw: The mapping.
    :param model: Its config model, whose fields (and ``defaults``) are the accepted keys.
    :param noun: What the mapping is (``"featurizer"``), for the messages.
    :param hint: Where the value of a mistyped key likely belongs.
    :returns: The fields, ``defaults`` still in.
    :raises ValueError: If *raw* is not a mapping with ``name`` (such as the list or one-key form), or
        has a key *model* does not accept.
    """
    if not isinstance(raw, Mapping) or "name" not in raw:
        raise ValueError(f"A {noun} must be a recipe string or a mapping with a 'name' key; {_SEE_RECIPES}")
    accepted = [*model.model_fields, DEFAULTS]
    unknown = [str(key) for key in raw if key not in accepted]
    if unknown:
        raise ValueError(
            f"Extra inputs are not permitted: {', '.join(unknown)}. "
            f"A {noun} accepts the keys {', '.join(accepted)}; {hint}"
        )
    return dict(raw)


def fold_defaults(fields: dict[str, Any], cls: type[Any], what: str) -> None:
    """Move the ``default`` of the entries *fields* names under ``defaults`` into its ``hyperparameter_space``.

    The space is the declared one, else the class's, so the config records the complete space it tunes.

    :param fields: Featurizer or predictor fields holding ``defaults``; changed in place.
    :param cls: The registered component class.
    :param what: The component, for the messages (``"predictor 'elasticNet'"``).
    :raises ValueError: If ``defaults`` is not a mapping or names a key that is not in the space.
    """
    defaults = fields.pop(DEFAULTS)
    if not isinstance(defaults, Mapping):
        raise ValueError(f"defaults of {what} must be a mapping of hyperparameter name to value")
    space = effective_space(fields.get("hyperparameter_space"), cls)
    for key, value in defaults.items():
        if key not in space:
            raise ValueError(
                f"defaults of {what}: {key!r} is not a tunable hyperparameter "
                f"(tunable: {', '.join(sorted(space)) or 'none'}); put fixed constructor values under 'options'"
            )
        space[key] = {**space[key], "default": value}
    fields["hyperparameter_space"] = space
