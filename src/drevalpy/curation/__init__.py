"""Concentration-response curve fitting via CurveCurator, returning AnnData.

:func:`curate` is the single entry point. It groups the well-level measurements into numbered
concentration series (:mod:`drevalpy.curation._series`), fits one pooled curve per pair with CurveCurator
(:mod:`drevalpy.curation._curvecurator`), optionally fits every series on its own
(:mod:`drevalpy.curation._replicate_fits`), and pivots the metrics into an
:class:`~anndata.AnnData` (:mod:`drevalpy.curation._metrics`). The fits run in chunks, here in
local processes and, through ``drevalpy curation``, as separate jobs: :func:`plan` splits the
table into chunks, :func:`fit_chunk` fits one chunk and :func:`collect` assembles the fits, so
``curate(table)`` is ``collect(plan(table), ...)`` over the fitted chunks
(:mod:`drevalpy.curation._plan`).

Fitting is identifier-agnostic - CurveCurator groups by concentration range and treats
``sample``/``drug`` purely as labels - and :func:`curate` keys the returned
``obs_names``/``var_names`` from whatever those two columns held. A pipeline can
therefore curate on *native* identifiers, persist the ``.h5ad``, and resolve
identity (Cellosaurus accessions, PubChem CIDs, duplicate collapse) in a later,
cheap stage that only renames indices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from drevalpy.curation._curvecurator import DEFAULT_FIT_SPEED
from drevalpy.curation._plan import DEFAULT_MAX_CHUNK_SIZE, collect, fit_chunk, plan, run_chunks
from drevalpy.curation._series import DEFAULT_MIN_CONCENTRATIONS

if TYPE_CHECKING:
    from collections.abc import Sequence

    import anndata
    import pandas as pd

    from drevalpy.curation._curvecurator import FitSpeed


__all__ = [
    "collect",
    "curate",
    "fit_chunk",
    "plan",
]


def curate(
    table: pd.DataFrame,
    *,
    replicate_fits: bool = False,
    min_concentrations: int = DEFAULT_MIN_CONCENTRATIONS,
    metadata: Sequence[str] = (),
    normalize: bool = False,
    fit_speed: FitSpeed | str = DEFAULT_FIT_SPEED,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    max_workers: int = 4,
) -> anndata.AnnData:
    """Fit concentration-response curves and return an AnnData of curve metrics.

    The wells of each pair are grouped into concentration series (one per ``replicate`` value), and
    the series of each pair are fitted together as one pooled curve. With *replicate_fits*,
    every series is also fitted on its own, which shows how well the replicates of a pair
    agree. See :mod:`drevalpy.curation._series` for how series are formed and numbered.

    Before anything is fitted, :class:`~drevalpy.errors.InvalidInputError` rejects a *table* that
    lacks a required column or has an unexpected one, and an unsupported *fit_speed*.

    :param table: Well-level table. Required columns: ``sample``, ``drug``, ``concentration``
        (in µM) and ``intensity`` (viability relative to the untreated control). Optional:
        the replicate hierarchy ``screen``, ``culture`` (one independently seeded culture: series of
        one culture are technical replicates, different cultures of a pair biological replicates),
        ``plate`` and ``date`` (ISO day); the conditions ``assay``, ``duration_h`` and
        ``seeding_density``; ``replicate`` (one concentration series, such as a plate, within its
        culture) and ``position`` (well order, which splits a series whose every concentration was
        measured several times into one series per block). See :mod:`drevalpy.curation._series`
        for the values each holds. The ``sample`` and ``drug`` values are
        opaque labels, so native identifiers are fine - they become the
        ``obs_names``/``var_names`` of the result.
    :param replicate_fits: Whether to also fit every series on its own and store the
        replicate-fits table in ``uns["replicate_fits"]``.
    :param min_concentrations: Minimum number of distinct concentrations for a series to be fitted at all;
        shorter series are left out of the pooled fit and listed as ``too_few_doses``.
    :param metadata: Further columns of *table* to keep per series in the replicate-fits table,
        lowercased. Values that differ within one series are ``;``-joined.
    :param normalize: Whether to apply median-centric normalization before fitting. Factors are
        computed once per concentration-range group, not per chunk.
    :param fit_speed: Fitting thoroughness; the default is the only level that gives reproducible
        pEC50 values, see :class:`~drevalpy.curation._curvecurator.FitSpeed`.
    :param max_chunk_size: Maximum number of curves in one chunk, the unit of parallel work.
        The result does not depend on this value.
    :param max_workers: Number of local processes fitting the chunks.

    :returns: AnnData of shape (n_samples, n_drugs), indexed by the labels that were
        fitted. ``X`` holds pEC50; every other curve metric is a layer - the derived
        ``EC50``/``IC50``/``LN_IC50``, the goodness-of-fit columns, and the
        per-parameter standard errors ``pec50_error``/``slope_error``/
        ``front_error``/``back_error``, the six parameter covariances ``cov_*``, and the range
        metrics ``min_concentration``/``max_concentration`` (µM, over the pair's eligible series),
        ``ic50_range`` (code -1/0/1 for an IC50 below/within/above the tested range), ``ln_ic50_error``
        and ``auc_error`` (delta-method standard errors). The layers ``n_series``, ``n_cultures``,
        ``n_plates`` and ``n_screens`` count what each pooled curve was fitted from (NaN where
        the input records no such level). ``AUC_harmonized`` and ``AUC_harmonized_error`` integrate
        every curve of a drug over one range, the drug's median ``min_concentration`` to its median
        ``max_concentration``, recorded in the ``var`` columns ``auc_harmonized_low``/``auc_harmonized_high``
        (see :func:`drevalpy.data.add_harmonized_auc`). No quality filtering is applied. With
        *replicate_fits*, ``uns["replicate_fits"]`` holds one row per series, with its hierarchy,
        conditions, ``in_pooled_fit``, ``min_concentration``/``max_concentration`` and the metrics
        above (``ic50_range`` as the text ``below``/``within``/``above``; ``AUC_harmonized`` over the
        drug's range).
    """
    work = plan(
        table,
        replicate_fits=replicate_fits,
        min_concentrations=min_concentrations,
        metadata=metadata,
        normalize=normalize,
        fit_speed=fit_speed,
        max_chunk_size=max_chunk_size,
    )
    return collect(work, run_chunks(work.chunks, max_workers))
