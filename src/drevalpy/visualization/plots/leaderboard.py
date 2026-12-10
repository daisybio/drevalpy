"""Leaderboard plot (Matplotlib).

The panels are the four of the DrEvalPy 1.7.0 leaderboard: normalized Pearson, RMSE, raw Pearson and
per-drug Pearson. Raw Pearson is left out of an experiment that was not normalized, where it
would repeat the first panel, and per-drug Pearson when no model has a defined value. The
table behind them is built in :mod:`drevalpy.visualization.plots._leaderboard_table`, the
drawing in :mod:`drevalpy.visualization.plots._leaderboard_draw`.

Transductive models see the features of the predicted entities when fitted, so they never win a medal.
:class:`~drevalpy.visualization.plots._leaderboard_table.TransductiveMode` chooses what the plot does with them:
hatch their bars (``mark``, the default), rank them in a block of panels of their own below the inductive
models (``separate``) or drop them (``exclude``). The mode is the ``transductive`` argument of
:class:`LeaderboardPlot`.

``matplotlib`` is imported inside the drawing helpers rather than at module scope:
``drevalpy.registry`` imports every builtin visualization on ``import drevalpy``, so a
module-scope import would put the whole pyplot stack on the startup path of every CLI
invocation. See ``tests/test_import_cost_policy.py``.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.registry.visualization import register
from drevalpy.visualization.base import Plot
from drevalpy.visualization.plots._leaderboard_draw import (
    DARK_THEME,
    Panel,
    draw_gradient_title,
    draw_legend,
    draw_ranked_metric_axis,
    get_test_mode_name,
    rc_theme,
)
from drevalpy.visualization.plots._leaderboard_table import TransductiveMode, build_leaderboard_df, leaderboard_blocks
from drevalpy.visualization.plots._utils import placeholder_figure
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from drevalpy.types.results import ExperimentResult

logger = logging.getLogger(__name__)


def _figure_geometry(n_models: int) -> tuple[float, int]:
    """Size the figure so every model keeps a legible tick label.

    The panels carry one tick label per model, so a fixed 12-inch canvas turns
    into an unreadable smear past roughly 20 models - the 96-model production
    report is the case that matters. Height grows linearly with the model count
    and the font shrinks back towards its base size as the list gets long.

    :param n_models: Number of models being ranked.
    :returns: ``(height_inches_per_row_of_panels, font_size_offset)``.
    """
    height = min(max(12.0, 1.4 + 0.34 * n_models), 60.0)
    font_adder = 6 if n_models <= 20 else (3 if n_models <= 50 else 1)
    return height, font_adder


def _panels(df: pd.DataFrame, normalized: bool) -> list[Panel]:
    """Choose the panels to draw, in reading order.

    :param df: The leaderboard table.
    :param normalized: Whether the experiment was normalized against a reference model.
    :returns: Normalized (or plain) Pearson and RMSE always, then raw Pearson if the experiment was normalized
        and has raw values, then per-drug Pearson if any model has one.
    """
    panels = [
        Panel(
            "PCC",
            False,
            "Normalized PCC" if normalized else "PCC",
            f"{'Normalized ' if normalized else ''}Pearson  \u2191  higher is better",
            "#29ABCA",
        ),
        Panel("RMSE", True, "Root Mean Square Error", "RMSE  \u2193  lower is better", "#FF6B9D"),
    ]
    if normalized and df["Pearson"].notna().any():
        panels.append(Panel("Pearson", False, "Raw PCC", "Raw PCC  \u2191  higher is better", "#14B8A6"))
    if df["Pearson_per_drug"].notna().any():
        panels.append(
            Panel(
                "Pearson_per_drug",
                False,
                "Per-drug Pearson",
                "Per-drug Pearson  \u2191  higher is better",
                "#F59E0B",
            )
        )
    return panels


def _block_axes(fig: Figure, blocks: list[tuple[str, pd.DataFrame]], n_rows: int) -> list[list[Axes]]:
    """Lay out the axes of every block, one grid of ``n_rows`` rows of two panels per block, top to bottom.

    Each block is as tall as a figure of its own models would be, so the rows of a long block keep their
    legible tick labels beside the rows of a short one.

    :param fig: The figure.
    :param blocks: The blocks from :func:`~drevalpy.visualization.plots._leaderboard_table.leaderboard_blocks`.
    :param n_rows: Rows of panels per block.
    :returns: The axes of each block, in reading order.
    """
    heights = [_figure_geometry(len(block))[0] for _, block in blocks]
    grid = {"height_ratios": np.repeat(heights, n_rows)}
    axes = np.atleast_1d(fig.subplots(n_rows * len(blocks), 2, gridspec_kw=grid)).ravel().tolist()
    fig.subplots_adjust(wspace=0.4, hspace=0.3)
    return [axes[i * n_rows * 2 : (i + 1) * n_rows * 2] for i in range(len(blocks))]


@register(
    "leaderboard", description="Leaderboard visualization of normalized PCC, RMSE, raw and per-drug Pearson rankings"
)
class LeaderboardPlot(Plot):
    """Leaderboard of up to four ranked panels using Matplotlib."""

    requirements = frozenset({PlotRequirement.MULTIPLE_RANKED_MODELS})

    def __init__(self, transductive: TransductiveMode = TransductiveMode.MARK) -> None:
        """Choose how transductive models are shown.

        :param transductive: ``"mark"`` hatches their bars, ``"separate"`` ranks them in a block of their own and
            ``"exclude"`` drops them; none of them wins a medal.
        """
        self.transductive = TransductiveMode(transductive)

    def figure(self, result: ExperimentResult) -> Figure:
        """Rank the models and draw the leaderboard panels.

        The dark theme is applied with :func:`matplotlib.rc_context`, so drawing leaves ``rcParams`` as they were.

        :param result: Experiment result with multiple models.
        :returns: The leaderboard, or a placeholder figure when no model has a finite Pearson or RMSE.
        """
        import matplotlib
        import pandas as pd
        from matplotlib.figure import Figure

        colors = DARK_THEME

        blocks = leaderboard_blocks(build_leaderboard_df(result), self.transductive)
        df = pd.concat([block for _, block in blocks])
        if not np.isfinite(df[["PCC", "RMSE"]].to_numpy(dtype=float)).any():
            logger.warning("leaderboard: no finite Pearson/RMSE values to rank; emitting a placeholder panel")
            return placeholder_figure("No data available for leaderboard", (10, 4))

        normalized = result.normalized_by is not None
        panels = _panels(df, normalized)
        n_rows = 1 if len(panels) <= 2 else 2
        n_ranked = int(df[[panel.column for panel in panels]].notna().any(axis=1).sum())
        # One tick label per model, so a 96-model experiment needs ~4x the height a
        # 12-model one does or the names overlap into an unreadable smear.
        font_adder = _figure_geometry(n_ranked)[1]
        fig_height = sum(_figure_geometry(len(block))[0] * n_rows for _, block in blocks)

        # The theme applies while the artists are built; every size and color a later draw would read from
        # rcParams is set on the artist, so saving the figure outside the context renders the same.
        with matplotlib.rc_context(rc_theme(font_adder)):
            fig = Figure(figsize=(16, fig_height), facecolor=colors["background"])
            for (name, block), axes in zip(blocks, _block_axes(fig, blocks, n_rows), strict=True):
                for ax in axes[len(panels) :]:
                    ax.axis("off")
                for ax, panel in zip(axes, panels, strict=False):
                    titled = dataclasses.replace(panel, title=f"{name}: {panel.title}" if name else panel.title)
                    draw_ranked_metric_axis(ax, block, titled, font_adder)

            # Header and footer are placed in figure fractions but should occupy a constant
            # number of inches, or a 96-model figure reserves a third of its canvas for them.
            header = 1.8 / fig_height
            footer = 0.9 / fig_height
            draw_gradient_title(fig, "DrEval Challenge Leaderboard", font_adder, y=1 - header * 0.28)
            test_mode = get_test_mode_name(result.split_mode, result.max_folds)
            fig.text(
                0.5,
                1 - header * 0.75,
                f"{result.dataset_name} Dataset  \u2022  {result.measure}  \u2022  {test_mode}",
                ha="center",
                fontsize=12 + font_adder,
                color=colors["text_secondary"],
            )
            draw_legend(fig, font_adder, y=footer * 0.25, transductive=bool(df["is_transductive"].any()))

            fig.tight_layout(rect=(0, footer, 1, 1 - header))

        return fig
