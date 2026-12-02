"""``drevalpy curation`` command group: dose-response curve curation, one command per :mod:`drevalpy.curation` function.

Each command reads its file arguments, calls the function of the same name with the same parameters
and writes what it returns to ``--output``: ``curate`` reads a well-level dose-response table and
writes the AnnData a full curation produces - see :mod:`drevalpy.curation`. The ``.h5ad`` is the only output: because
:func:`drevalpy.curation.curate` keys ``obs_names``/``var_names`` from the ``sample``/``drug``
columns it was given, a pipeline can curate on native identifiers and remap the indices in a
later, cheap stage.

``plan``, ``fit-chunk`` and ``collect`` run the same curation as separate steps, so a workflow
manager can fit the chunks as parallel jobs on a cluster. ``plan`` saves a :class:`~drevalpy.curation.Plan`
to a directory, ``fit-chunk`` loads one :class:`~drevalpy.curation.Chunk` of it and writes its fit
(:func:`drevalpy.curation._plan.write_fitted`), and ``collect`` loads the plan and reads the fit of every chunk
under the fitted directory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import typer

from drevalpy.curation._fit import FitOptions, FitSpeed
from drevalpy.curation._series import DEFAULT_MIN_DOSES

if TYPE_CHECKING:
    import pandas as pd

curation_app = typer.Typer(
    name="curation",
    help="Fit dose-response curves, in one process or as separate steps.",
    no_args_is_help=True,
)

_Table = Annotated[
    str, typer.Argument(metavar="TABLE", help="Path to a CSV or Parquet file with well-level dose-response data.")
]
_Normalize = Annotated[bool, typer.Option("--normalize", help="Apply normalization before fitting.")]
_FitSpeedOption = Annotated[FitSpeed, typer.Option("--fit-speed", case_sensitive=False, help="Fitting thoroughness.")]
_ReplicateFits = Annotated[
    bool, typer.Option("--replicate-fits", help='Also fit every replicate on its own, into uns["replicate_fits"].')
]
_MinDoses = Annotated[
    int, typer.Option("--min-doses", min=1, help="Minimum number of distinct doses for a series to be fitted.")
]
_Metadata = Annotated[
    list[str] | None,
    typer.Option("--metadata", help="Column to keep per series in the replicate-fits table; repeatable."),
]
_MaxChunkSize = Annotated[
    int, typer.Option("--max-chunk-size", min=1, help="Maximum number of curves fitted in one chunk.")
]


def _read_table(path: str) -> pd.DataFrame:
    """Read a long-form dose-response table from CSV or Parquet.

    :param path: Path to a ``.csv``, ``.parquet`` or ``.pq`` file.
    :returns: The parsed frame.
    :raises typer.BadParameter: If the suffix is not a supported format.
    """
    import pandas as pd
    from upath import UPath

    file = UPath(path)
    suffix = file.suffix.lower()
    if suffix == ".csv":
        with file.open("rb") as handle:
            return pd.read_csv(handle)
    if suffix in (".parquet", ".pq"):
        with file.open("rb") as handle:
            return pd.read_parquet(handle)
    raise typer.BadParameter(f"Unsupported file format: {suffix}. Use .csv or .parquet.")


@curation_app.command("curate")
def curate_cmd(
    table: _Table,
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5ad file path.")],
    max_workers: Annotated[int, typer.Option("--max-workers", help="Number of worker processes.")] = 4,
    normalize: _Normalize = False,
    fit_speed: _FitSpeedOption = FitOptions.fit_speed,
    replicate_fits: _ReplicateFits = False,
    min_doses: _MinDoses = DEFAULT_MIN_DOSES,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = FitOptions.max_chunk_size,
) -> None:
    """Fit dose-response curves from a CSV/Parquet file and write AnnData to .h5ad."""
    from upath import UPath

    from drevalpy.curation import curate

    adata = curate(
        _read_table(table),
        replicate_fits=replicate_fits,
        min_doses=min_doses,
        metadata=tuple(metadata or ()),
        normalize=normalize,
        fit_speed=fit_speed,
        max_chunk_size=max_chunk_size,
        max_workers=max_workers,
    )
    adata.write_h5ad(UPath(output))


@curation_app.command("plan")
def plan_cmd(
    table: _Table,
    output: Annotated[
        str,
        typer.Option("--output", "-o", metavar="PLAN_DIR", help="Directory to write the plan and its `chunks/` to."),
    ],
    normalize: _Normalize = False,
    fit_speed: _FitSpeedOption = FitOptions.fit_speed,
    replicate_fits: _ReplicateFits = False,
    min_doses: _MinDoses = DEFAULT_MIN_DOSES,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = FitOptions.max_chunk_size,
) -> None:
    """Split a curation into chunks of curves, written as `PLAN_DIR/chunks/<name>.parquet`."""
    from drevalpy.curation import plan

    plan(
        _read_table(table),
        replicate_fits=replicate_fits,
        min_doses=min_doses,
        metadata=tuple(metadata or ()),
        normalize=normalize,
        fit_speed=fit_speed,
        max_chunk_size=max_chunk_size,
    ).save(output)


@curation_app.command("fit-chunk")
def fit_chunk_cmd(
    chunk: Annotated[str, typer.Argument(metavar="CHUNK", help="A chunk file written by `drevalpy curation plan`.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output Parquet file with the chunk's fitted curves.")],
) -> None:
    """Fit the curves of one chunk, on one core."""
    from upath import UPath

    from drevalpy.curation import Chunk, fit_chunk
    from drevalpy.curation._plan import write_fitted

    write_fitted(fit_chunk(Chunk.load(chunk)), UPath(output))


@curation_app.command("collect")
def collect_cmd(
    plan: Annotated[str, typer.Argument(metavar="PLAN_DIR", help="Directory written by `drevalpy curation plan`.")],
    fitted: Annotated[
        str,
        typer.Argument(
            metavar="FITTED_DIR", help="Directory holding `<chunk name>.parquet` from `fit-chunk` for every chunk."
        ),
    ],
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5ad file path.")],
) -> None:
    """Assemble the fitted chunks of a plan into the curve AnnData."""
    from upath import UPath

    from drevalpy.curation import Plan, collect
    from drevalpy.curation._plan import read_fitted

    work = Plan.load(plan)
    files = {chunk.name: UPath(fitted) / f"{chunk.name}.parquet" for chunk in work.chunks}
    collect(work, {name: read_fitted(file) for name, file in files.items() if file.exists()}).write_h5ad(UPath(output))
