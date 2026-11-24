"""Trusted PyTorch serialization boundary for drevalpy.

``torch`` is imported inside the functions that call it. Predictor modules
reach this module while ``drevalpy.registry`` registers builtins, so a
module-scope ``import torch`` would put ~0.33s on the startup path of every CLI
invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

from typing import Any

from upath import UPath as Path


def save_torch_payload(payload: Any, destination: Path | str) -> None:
    """Serialize ``payload`` with ``torch.save`` to a path.

    :param payload: Object to serialize.
    :param destination: Output path.
    """
    import torch

    torch.save(payload, destination)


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

    kwargs: dict[str, Any] = {} if map_location is None else {"map_location": map_location}
    data = torch.load(Path(source), weights_only=True, **kwargs)  # noqa: S614
    if not isinstance(data, dict):
        msg = "torch payload must be a state dict mapping"
        raise TypeError(msg)
    return data
