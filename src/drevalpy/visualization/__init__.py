"""Plots of experiment results and the report built from them.

User code saves plots as PNG files with :func:`save_png` and :func:`save_all_png`; the report itself is written
by :func:`drevalpy.report`. The plot interface for plugins is in :mod:`drevalpy.plugin`.
"""

__all__ = ["save_all_png", "save_png"]

from .base import save_png
from .report import save_all_png
