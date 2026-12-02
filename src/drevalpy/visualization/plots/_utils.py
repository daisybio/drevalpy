"""Shared utilities for visualization plot implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.figure import Figure

    from drevalpy.types.results import ExperimentResult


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


def runs_frame(result: ExperimentResult) -> pd.DataFrame:
    """Flatten every ordinary run of *result* into one row per model and fold.

    Columns are ``algorithm`` plus one per metric the run reports.

    :param result: Experiment result to flatten.
    :returns: The per-run frame.
    """
    import pandas as pd

    return pd.DataFrame(
        [
            {"algorithm": run.identity.model_name, **run.metrics}
            for model in result.models
            for run in model.select_runs()
        ]
    )
