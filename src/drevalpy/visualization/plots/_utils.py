"""Shared utilities for visualization plot implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    import plotly.graph_objects as go
    from matplotlib.figure import Figure

    from drevalpy.types.results import ModelResult

#: Appended to the label of a transductive model in every plot that names models.
TRANSDUCTIVE_MARK = "†"

#: The one line that explains :data:`TRANSDUCTIVE_MARK`, shown once on a plot that carries it.
TRANSDUCTIVE_NOTE = f"{TRANSDUCTIVE_MARK} transductive: sees the features of the predicted samples or drugs when fitted"


def model_labels(models: Iterable[ModelResult]) -> dict[str, str]:
    """Label each model for a plot: its name, followed by the transductive mark when it is transductive.

    A model whose transductiveness is unknown (``ModelResult.transductive`` is ``None``) gets no mark.

    :param models: The models the plot names.
    :returns: The label of each model, keyed by model name.
    """
    return {
        model.model_name: model.model_name + TRANSDUCTIVE_MARK if model.transductive else model.model_name
        for model in models
    }


def transductive_note(labels: Iterable[str]) -> str | None:
    """Return :data:`TRANSDUCTIVE_NOTE` when one of the plotted *labels* carries the mark.

    :param labels: The model labels a plot shows, from :func:`model_labels`.
    :returns: The note, or ``None`` when no label is marked and there is nothing to explain.
    """
    return TRANSDUCTIVE_NOTE if any(label.endswith(TRANSDUCTIVE_MARK) for label in labels) else None


def note_on_plotly(fig: go.Figure, labels: Iterable[str]) -> None:
    """Explain the mark as the subtitle of a Plotly figure that shows a marked label, which needs a title.

    :param fig: The figure, with a title.
    :param labels: The model labels the figure shows, from :func:`model_labels`.
    """
    if (note := transductive_note(labels)) is not None:
        fig.update_layout(title_subtitle_text=note)


def note_on_matplotlib(fig: Figure, labels: Iterable[str]) -> None:
    """Explain the mark as a line under a Matplotlib figure that shows a marked label.

    :param fig: The figure.
    :param labels: The model labels the figure shows, from :func:`model_labels`.
    """
    if (note := transductive_note(labels)) is not None:
        fig.supxlabel(note, x=0.01, ha="left", fontsize=9)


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
