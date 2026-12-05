"""Keep the global annotations of a MuData as drevalpy writes them.

drevalpy sets the global ``obs`` of a MuData itself, so ``MuData.update()`` must not pull the
``obs``/``var`` columns of each modality into it. mudata 0.4 does not pull by default and sets this
in ``mudata.settings``; mudata 0.3 pulls unless ``mudata.set_options(pull_on_update=False)`` is in
effect. mudata 0.4 needs Python 3.12, so Python 3.11 still installs 0.3: drop the ``set_options``
branch with Python 3.11.

``mudata`` is imported inside the function; see :mod:`drevalpy.types.data.dataset._dataset`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import AbstractContextManager


def no_pull_on_update() -> AbstractContextManager[object]:
    """Return a context in which building, reading and writing a MuData leaves its global annotations alone.

    :returns: A context manager; wrap every ``MuData(...)``, ``update()``, ``read_h5mu`` and ``write`` in it.
    """
    import mudata as md

    if hasattr(md, "settings"):
        return md.settings.override(pull_on_update=False)
    return md.set_options(pull_on_update=False)
