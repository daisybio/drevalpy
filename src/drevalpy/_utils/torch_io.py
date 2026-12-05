"""Trusted loading of PyTorch state dicts for drevalpy.

``torch`` is imported inside the functions that call it. Predictor modules
reach this module while ``drevalpy.registry`` registers builtins, so a
module-scope ``import torch`` would put ~0.33s on the startup path of every CLI
invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import Any

from upath import UPath as Path


def load_state_dict(
    source: Path | str,
    *,
    map_location: Any | None = None,
) -> dict[str, Any]:
    """Load a PyTorch state dict mapping from a trusted local source.

    :param source: Path of a file containing a state dict.
    :param map_location: Optional device remapping passed through to ``torch.load``.
    :returns: Mapping of parameter names to tensors.
    :raises TypeError: If the deserialized payload is not a mapping.
    """
    import torch

    data = torch.load(Path(source), weights_only=True, map_location=map_location)  # noqa: S614
    if not isinstance(data, dict):
        msg = "torch payload must be a state dict mapping"
        raise TypeError(msg)
    return data
