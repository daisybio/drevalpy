"""Critical difference diagram (Matplotlib).

This module deliberately does **not** call :func:`matplotlib.use`. It used to
select the ``agg`` backend at import time, but ``drevalpy.registry`` imports
every builtin visualization on ``import drevalpy``, so that one line switched the
backend for the whole process and silently disabled inline plotting in any
notebook that merely imported the library. Matplotlib already falls back to
``agg`` when no display is available, so headless rendering needs no help, and
:func:`~drevalpy.visualization.base.save_png` writes through ``Figure.savefig``, which is
backend-independent.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from drevalpy.evaluation import Metric
from drevalpy.registry.visualization import register
from drevalpy.visualization.base import Plot
from drevalpy.visualization.plots._utils import placeholder_figure
from drevalpy.visualization.requirements import PlotRequirement

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from drevalpy.types.results import ExperimentResult

logger = logging.getLogger(__name__)


def _build_cd_df(result: ExperimentResult, metric: Metric) -> pd.DataFrame:
    """Build DataFrame for CD plot: columns algorithm, CV_split, <metric>.

    :param result: Experiment to rank.
    :param metric: Metric to rank by.
    :returns: One row per non-randomized run, with NaN rows dropped. The reference model of a
        normalized experiment takes part, as in 1.6.1, with its metrics normalized against itself.
    """
    import pandas as pd

    runs = [run for model in result.models for run in model.select_runs()] + list(result.reference_runs)
    rows = [
        {
            "algorithm": run.identity.model_name,
            "CV_split": run.identity.fold_index,
            metric: run.metrics.get(metric, float("nan")),
        }
        for run in runs
    ]
    return pd.DataFrame(rows, columns=["algorithm", "CV_split", metric]).dropna(subset=[metric])


def _generate_discrete_palette(n_colors: int) -> list[str]:
    """Pick *n_colors* hex colors: the D3 palette, stretched by linear interpolation past its ten colors.

    :param n_colors: Number of colors.
    :returns: *n_colors* distinct hex colors.
    """
    import plotly.colors as pc
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    base_palette = pc.qualitative.D3
    if n_colors <= len(base_palette):
        return list(base_palette[:n_colors])
    colormap = LinearSegmentedColormap.from_list("d3", base_palette)
    return [to_hex(color) for color in colormap(np.linspace(0, 1, n_colors))]


#: Matplotlib properties of the diagram: the markers on the rank axis, the model labels and the crossbars.
_MARKER_PROPS = {"zorder": 3}
_LABEL_PROPS = {"va": "center", "fontsize": 16, "weight": "heavy"}
_CROSSBAR_PROPS = {"zorder": 3, "linewidth": 4}
_TEXT_H_MARGIN = 0.01


def _crossbar_sets(sig_matrix: pd.DataFrame) -> dict[str, set[str]]:
    """Group each model with the models it does not differ from significantly.

    :param sig_matrix: Pairwise p-values of the post-hoc test, models by models.
    :returns: For each model, the set of the models whose difference to it is not significant, itself included.
    """
    from scikit_posthocs import sign_array

    not_different = sign_array(sig_matrix) != 1
    return {alg: {*sig_matrix.columns[row], alg} for alg, row in zip(sig_matrix.index, not_different, strict=True)}


def _draw_crossbars(ax: Axes, ranks: pd.Series, crossbar_sets: dict[str, set[str]], color_palette: dict) -> float:
    ypos = -0.5
    for alg in ranks.index:
        bar = crossbar_sets[alg]
        if len(bar) == 1:
            continue
        ax.plot([ranks[i] for i in bar], [ypos] * len(bar), color=color_palette[alg], **_CROSSBAR_PROPS)
        ypos -= 0.5
    return ypos


def _plot_rank_items(
    ax: Axes,
    points: pd.Series,
    *,
    xpos: float,
    label_fmt: str,
    color_palette: dict,
    label_props: dict,
    ypos_start: float,
) -> None:
    ypos = ypos_start
    for label, rank in points.items():
        color = color_palette[label]
        ax.plot([xpos, rank, rank], [ypos, ypos, 0], c=color)
        ax.scatter(rank, 0, color=color, **_MARKER_PROPS)
        ax.text(xpos, ypos, label_fmt.format(label=label, rank=rank), color=color, **label_props)
        ypos -= 0.5


def _critical_difference_diagram(ranks: pd.Series, sig_matrix: pd.DataFrame, color_palette: dict, ax: Axes) -> None:
    """Draw the critical difference diagram on the given axes."""
    ax.yaxis.set_visible(False)
    for spine in ("right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.spines["top"].set_position("zero")

    ranks_sorted = ranks.sort_values()
    lowest_y = _draw_crossbars(ax, ranks_sorted, _crossbar_sets(sig_matrix), color_palette)

    left_points_n = len(ranks_sorted) // 2
    points_left = ranks_sorted.iloc[:left_points_n]
    points_right = ranks_sorted.iloc[left_points_n:]

    _plot_rank_items(
        ax,
        points_left,
        xpos=points_left.iloc[0] - _TEXT_H_MARGIN,
        label_fmt="{label} ({rank:.2g})",
        color_palette=color_palette,
        label_props={"ha": "right", **_LABEL_PROPS},
        ypos_start=lowest_y - 0.5,
    )

    if len(points_right) > 0:
        _plot_rank_items(
            ax,
            points_right[::-1],
            xpos=points_right.iloc[-1] + _TEXT_H_MARGIN,
            label_fmt="({rank:.2g}) {label}",
            color_palette=color_palette,
            label_props={"ha": "left", **_LABEL_PROPS},
            ypos_start=lowest_y - 0.5,
        )


@register("critical_difference", description="Critical difference diagram with Friedman test and model rankings")
class CriticalDifferencePlot(Plot):
    """Critical difference rank diagram using Matplotlib."""

    requirements = frozenset({PlotRequirement.AT_LEAST_THREE_RANKED_MODELS, PlotRequirement.MULTIPLE_FOLDS})

    def __init__(self, metric: Metric = Metric.MSE) -> None:
        """Choose the metric the models are ranked by.

        :param metric: Metric to rank models by.
        """
        self.metric = metric

    def figure(self, result: ExperimentResult) -> Figure:
        """Rank the models, run the Friedman and Conover tests, and draw the diagram.

        :param result: Experiment result with at least three models and multiple folds.
        :returns: The diagram, or a placeholder figure when fewer than three models share the same number of folds.
        """
        import pandas as pd
        import scikit_posthocs as sp
        from matplotlib.figure import Figure
        from scipy import stats

        metric = self.metric

        eval_df = _build_cd_df(result, metric)
        if eval_df.empty:
            logger.warning(
                "critical_difference: no finite %s values across folds; emitting a placeholder panel", metric
            )
            return placeholder_figure("No data available", (10, 4))

        if metric.direction == "min":
            eval_df[metric] = -eval_df[metric]

        input_friedman = eval_df.groupby("algorithm")[metric].apply(list)
        table_lengths = input_friedman.apply(len)
        most_common_length = table_lengths.mode().values[0]
        input_friedman = input_friedman[table_lengths == most_common_length]
        algorithms_included = set(input_friedman.index)

        # The requirements ensure three models; models with other fold counts than the most common one drop out.
        if len(algorithms_included) < 3:
            logger.warning(
                "critical_difference: only %d models share %d folds of %s; skipping the Friedman test",
                len(algorithms_included),
                most_common_length,
                metric,
            )
            return placeholder_figure("Not enough comparable models", (10, 4))

        friedman_p_value = stats.friedmanchisquare(*input_friedman).pvalue

        eval_df = eval_df[eval_df["algorithm"].isin(algorithms_included)]
        input_conover = eval_df.pivot_table(index="CV_split", columns="algorithm", values=metric)
        test_results = pd.DataFrame(sp.posthoc_conover_friedman(input_conover, p_adjust="fdr_bh"))
        average_ranks = input_conover.rank(ascending=False, axis=1).mean(axis=0)

        fig = Figure(figsize=(12, max(4, len(algorithms_included) * 0.8)))
        ax = fig.add_subplot()
        ax.set_title(
            f"Critical Difference Diagram: Metric: {metric}.\nOverall Friedman-Chi2 p-value: {friedman_p_value:.2e}",
            fontsize=20,
        )

        generated_colors = _generate_discrete_palette(len(input_conover.columns))
        color_palette = dict(zip(input_conover.columns, generated_colors, strict=True))

        _critical_difference_diagram(ranks=average_ranks, sig_matrix=test_results, color_palette=color_palette, ax=ax)

        return fig
