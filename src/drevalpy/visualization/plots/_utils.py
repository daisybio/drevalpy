"""Shared utilities for visualization plot implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def placeholder_figure(message: str, figsize: tuple[float, float]) -> Figure:
    """Draw a figure holding only *message*, for a plot with nothing to show.

    :param message: Text centred on the otherwise empty figure.
    :param figsize: Figure size in inches.
    :returns: The Matplotlib figure, built directly so it never enters pyplot's registry.
    """
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.add_subplot()
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_axis_off()
    return fig
