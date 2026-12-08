"""Build a report from plots and write it with MultiQC.

:func:`report` (``drevalpy.report``) draws the plots into a :class:`Report`, a plain value; MultiQC's global state
is touched only by :meth:`Report.save`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

from upath import UPath

from drevalpy._utils._progress import log_stage, rss_gb
from drevalpy._utils.filenames import safe_filename
from drevalpy.types.results import ExperimentResult, ModelResult, RunResult
from drevalpy.visualization.base import Plot, Section, is_matplotlib_figure, plotly_png_supported, write_png
from drevalpy.visualization.plots._utils import TRANSDUCTIVE_NOTE

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from drevalpy.types.results.failure import RunFailure

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportModule:
    """One module of a report: a titled group of sections, such as one plot of one model.

    :param name: Module title.
    :param anchor: Module anchor, unique within the report.
    :param sections: Sections the module shows, in order.
    """

    name: str
    anchor: str
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class Report:
    """A report that has been built but not written: its title and modules.

    :param title: Report title; the HTML file is named after it.
    :param modules: Modules in the order the report shows them.
    """

    title: str
    modules: tuple[ReportModule, ...]

    def save(self, directory: str | UPath) -> None:
        """Write the report as MultiQC HTML, ``<title>_multiqc_report.html``, into *directory*.

        This is the only place that touches MultiQC's global report state, which it resets first.

        :param directory: Directory the report is written to; created when missing.
        """
        import multiqc

        out = UPath(directory)
        out.mkdir(parents=True, exist_ok=True)
        log_stage(
            logger,
            f"report: writing {len(self.modules)} modules / "
            f"{sum(len(module.sections) for module in self.modules)} sections to {out}",
        )
        multiqc.reset()
        for module in self.modules:
            multiqc_module = multiqc.BaseMultiqcModule(name=module.name, anchor=module.anchor)
            for section in module.sections:
                multiqc_module.add_section(
                    content=section.content or "",
                    name=section.name,
                    anchor=section.anchor,
                    description=section.description,
                )
            multiqc.report.modules.append(multiqc_module)
        multiqc.write_report(output_dir=str(out), title=self.title, force=True)
        log_stage(logger, "report: written")


def _failures_module(failures: Sequence[RunFailure]) -> ReportModule:
    """Build the "Failed runs" module that lists every recorded failure.

    :param failures: Failures recorded on the experiment.
    :returns: The module, holding one table section.
    """
    import pandas as pd

    table = pd.DataFrame(
        [
            {
                "Model": failure.identity.model_name,
                "Fold": failure.identity.fold_index,
                "Randomization": failure.identity.randomization.label if failure.identity.randomization else "",
                "Robustness repeat": ""
                if failure.identity.robustness_repeat is None
                else failure.identity.robustness_repeat,
                "Error": failure.error_type,
                "Message": failure.message,
            }
            for failure in failures
        ]
    )
    section = Section(
        name="Failed runs",
        anchor="failed_runs",
        description=f"{len(failures)} run(s) raised and have no result.",
        content=table.to_html(index=False, border=0, classes="table table-condensed"),
    )
    return ReportModule("Failed runs", "failed_runs", (section,))


def _transductive_module(experiment: ExperimentResult) -> ReportModule | None:
    """Build the "Transductive models" module that names the models whose rankings are not like for like.

    A transductive model sees the features of the predicted entities when fitted, so it must not be ranked silently
    among inductive models. Models that record nothing about it are listed too, since they may be transductive.

    :param experiment: The experiment to report on.
    :returns: The module, or ``None`` when every model is known to be inductive.
    """
    transductive = [model.model_name for model in experiment.models if model.transductive]
    unknown = [model.model_name for model in experiment.models if model.transductive is None]
    if not transductive and not unknown:
        return None
    paragraphs = []
    if transductive:
        paragraphs.append(
            f"Transductive models in the {escape(experiment.split_mode)} split: {escape(', '.join(transductive))}. "
            f"{escape(TRANSDUCTIVE_NOTE)}. Their task is easier than that of inductive models, so the plots mark them "
            "and the leaderboard awards them no medal."
        )
    if unknown:
        paragraphs.append(
            f"Not recorded whether these models are transductive: {escape(', '.join(unknown))}. "
            "They are treated as inductive."
        )
    section = Section(
        name="Transductive models",
        anchor="transductive_models",
        content="".join(f"<p>{paragraph}</p>" for paragraph in paragraphs),
    )
    return ReportModule("Transductive models", "transductive_models", (section,))


def _ensure_experiment(result: ExperimentResult | ModelResult | RunResult) -> ExperimentResult:
    """Wrap a ModelResult or RunResult into an ExperimentResult.

    :param result: Experiment, model, or run result.
    :returns: *result* itself if it already is an experiment, otherwise an experiment holding its runs.
    """
    if isinstance(result, RunResult):
        return ExperimentResult([result])
    if isinstance(result, ModelResult):
        return ExperimentResult(list(result.runs))
    return result


def _normalized(experiment: ExperimentResult, reference_model: str | None) -> ExperimentResult:
    """Normalize *experiment* against the reference model, if one is given.

    A caller that no longer needs its own reference to *experiment* drops it, so the pre-normalization
    arrays can be collected instead of being retained next to the normalized copy.

    :param experiment: Experiment to plot.
    :param reference_model: Model to normalize against, or ``None`` to keep the raw metrics.
    :returns: *experiment* itself, or its normalized copy.
    """
    if not reference_model:
        return experiment
    logger.info("Normalizing against reference model %r", reference_model)
    normalized = experiment.normalize(reference_model)
    logger.info("Normalized to %d models", normalized.n_models)
    return normalized


def _applicable_plots(
    experiment: ExperimentResult,
) -> Iterator[tuple[type[Plot], list[ExperimentResult | ModelResult]]]:
    """Pair every applicable plot with the results it consumes.

    :param experiment: Experiment to visualize.
    :yields: ``(plot class, targets)``: the whole experiment for an experiment-level plot,
        each model for a plot whose ``result_type`` is ``ModelResult``.
    """
    from drevalpy.registry.visualization import applicable

    for plot_cls in applicable(experiment):
        targets: list[ExperimentResult | ModelResult] = (
            list(experiment.models) if plot_cls.result_type is ModelResult else [experiment]
        )
        yield plot_cls, targets


def _plot_module(plot: Plot, target: ExperimentResult | ModelResult) -> ReportModule | None:
    """Draw one plot of one result into a module.

    The per-target timing and memory lines are logged at DEBUG; :func:`report` logs the
    INFO summary for the whole plot.

    :param plot: Plot to draw.
    :param target: The experiment, or one model of it.
    :returns: The module, or ``None`` when the plot has no section for *target*.
    """
    if isinstance(target, ModelResult):
        label, anchor = f"{plot.name} ({target.model_name})", f"{plot.name}_{target.model_name}"
    else:
        label = anchor = plot.name
    started = time.monotonic()
    rss_before = rss_gb()
    log_stage(logger, f"plot {label}: computing", level=logging.DEBUG)
    sections = plot.sections(target)
    logger.debug("plot %s: done in %.1fs, rss %+.2f GB", label, time.monotonic() - started, rss_gb() - rss_before)
    return ReportModule(label, anchor, tuple(sections)) if sections else None


def report(
    experiment: ExperimentResult | ModelResult | RunResult,
    *,
    title: str = "Drug Response Evaluation",
    reference_model: str | None = None,
) -> Report:
    """Build the MultiQC report of an experiment, with the plots that apply to its runs.

    Nothing is written until :meth:`Report.save`; ``drevalpy.report(experiment).save("report")`` writes the HTML into
    a directory. MultiQC loads in :meth:`Report.save`, and matplotlib and plotly when the first plot is drawn, not on
    ``import drevalpy``.

    :param experiment: The experiment to report on; a model or run result is reported as an experiment of its runs.
        Pass it inline (``report(ExperimentResult.load(path))``) to let the copy from before normalization be released.
    :param title: Report title.
    :param reference_model: Name of a model to normalize every metric against; ``None`` reports the raw metrics.
    :returns: The report, written with :meth:`Report.save`.
    """
    result = experiment
    experiment = _ensure_experiment(result)
    n_models = experiment.n_models
    logger.info(
        "Building report %r from %d models (%d model pairs)",
        title,
        n_models,
        n_models * (n_models - 1) // 2,
    )
    experiment = _normalized(experiment, reference_model)
    del result  # only the normalized copy is plotted from here on
    log_stage(logger, "report: experiment ready")

    modules: list[ReportModule] = []
    if (transductive_module := _transductive_module(experiment)) is not None:
        modules.append(transductive_module)
    for plot_cls, targets in _applicable_plots(experiment):
        plot_started = time.monotonic()
        plot = plot_cls()
        modules.extend(module for target in targets if (module := _plot_module(plot, target)) is not None)
        n_models = len(targets)
        scope = f"{n_models} model{'s' * (n_models != 1)} " if plot_cls.result_type is ModelResult else ""
        logger.info("plot %s: %sdone in %.1fs", plot.name, scope, time.monotonic() - plot_started)

    if experiment.failures:
        modules.append(_failures_module(experiment.failures))
    return Report(title, tuple(modules))


def save_all_png(
    result: ExperimentResult | ModelResult | RunResult,
    output_dir: str | UPath,
    *,
    reference_model: str | None = None,
) -> None:
    """Save all applicable plots as PNG files.

    On Windows, Plotly-based plots are skipped with a warning; see
    :func:`~drevalpy.visualization.base.plotly_png_supported`.

    :param result: Experiment, model, or run result.
    :param output_dir: Output directory for the PNG files.
    :param reference_model: If set, normalize metrics against this model.
    """
    experiment = _normalized(_ensure_experiment(result), reference_model)
    del result  # only the normalized copy is plotted from here on

    out = UPath(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    skipped: list[str] = []
    for plot_cls, targets in _applicable_plots(experiment):
        plot = plot_cls()
        for target in targets:
            figure = plot.figure(target)
            if not is_matplotlib_figure(figure) and not plotly_png_supported():
                skipped.append(plot.name)
                continue
            stem = f"{plot.name}_{safe_filename(target.model_name)}" if isinstance(target, ModelResult) else plot.name
            write_png(figure, out / f"{stem}.png")
    if skipped:
        logger.warning(
            "Skipped the Plotly plots %s: PNG export hangs on Windows with Kaleido 0.2.1.",
            ", ".join(sorted(set(skipped))),
        )
