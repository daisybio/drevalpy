"""``drevalpy curation`` command group: curve curation, one command per :mod:`drevalpy.curation` function.

Each command reads its file arguments, calls the function of the same name with the same parameters
and writes what it returns to ``--output``: ``curate`` reads a well-level concentration-response
table and writes the AnnData a full curation produces - see :mod:`drevalpy.curation`. The
``.h5ad`` is the only output: because :func:`drevalpy.curation.curate` keys
``obs_names``/``var_names`` from the ``sample``/``drug`` columns it was given, a pipeline can
curate on native identifiers and remap the indices in a later, cheap stage.

``plan``, ``fit-chunk`` and ``collect`` run the same curation as separate steps, so a workflow
manager can fit the chunks as parallel jobs on a cluster. ``plan`` writes each chunk to
``PLAN_DIR/chunks/<name>.parquet`` and, with replicate fits, the series table to
``PLAN_DIR/series.parquet``; ``fit-chunk`` reads one chunk and writes its fit, and ``collect`` reads
the plan back and the fit of every chunk under the fitted directory. A chunk file is the chunk's
:meth:`~pandas.DataFrame.to_parquet`, which keeps its ``attrs`` (:mod:`drevalpy.curation._plan`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import typer

from drevalpy.curation._curvecurator import DEFAULT_FIT_SPEED, FitSpeed
from drevalpy.curation._plan import DEFAULT_MAX_CHUNK_SIZE
from drevalpy.curation._series import DEFAULT_MIN_CONCENTRATIONS

if TYPE_CHECKING:
    import pandas as pd
    from upath import UPath

    from drevalpy.curation._plan import Plan

curation_app = typer.Typer(
    name="curation",
    help="Fit concentration-response curves, in one process or as separate steps.",
    no_args_is_help=True,
)

_Table = Annotated[
    str,
    typer.Argument(metavar="TABLE", help="Path to a CSV or Parquet file with well-level concentration-response data."),
]
_Normalize = Annotated[bool, typer.Option("--normalize", help="Apply normalization before fitting.")]
_FitSpeedOption = Annotated[FitSpeed, typer.Option("--fit-speed", case_sensitive=False, help="Fitting thoroughness.")]
_ReplicateFits = Annotated[
    bool, typer.Option("--replicate-fits", help='Also fit every replicate on its own, into uns["replicate_fits"].')
]
_MinConcentrations = Annotated[
    int,
    typer.Option(
        "--min-concentrations", min=1, help="Minimum number of distinct concentrations for a series to be fitted."
    ),
]
_Metadata = Annotated[
    list[str] | None,
    typer.Option("--metadata", help="Column to keep per series in the replicate-fits table; repeatable."),
]
_MaxChunkSize = Annotated[
    int, typer.Option("--max-chunk-size", min=1, help="Maximum number of curves fitted in one chunk.")
]


def _read_table(path: str) -> pd.DataFrame:
    """Read a long-form concentration-response table from CSV or Parquet.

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


def _write_parquet(frame: pd.DataFrame, path: UPath) -> None:
    """Write *frame*, with its ``attrs``, as a Parquet file, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        frame.rename(columns=str).to_parquet(handle, index=False)


def _read_parquet(path: UPath) -> pd.DataFrame:
    """Read a Parquet file written by :func:`_write_parquet`."""
    import pandas as pd

    with path.open("rb") as handle:
        return pd.read_parquet(handle)


def _load_plan(directory: UPath) -> Plan:
    """Read the plan ``drevalpy curation plan`` wrote to *directory*."""
    from drevalpy.curation._plan import Plan

    chunks = {path.stem: _read_parquet(path) for path in sorted((directory / "chunks").glob("*.parquet"))}
    series = directory / "series.parquet"
    return Plan(chunks, _read_parquet(series) if series.exists() else None)


@curation_app.command("curate")
def curate_cmd(
    table: _Table,
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5ad file path.")],
    max_workers: Annotated[int, typer.Option("--max-workers", help="Number of worker processes.")] = 4,
    normalize: _Normalize = False,
    fit_speed: _FitSpeedOption = DEFAULT_FIT_SPEED,
    replicate_fits: _ReplicateFits = False,
    min_concentrations: _MinConcentrations = DEFAULT_MIN_CONCENTRATIONS,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = DEFAULT_MAX_CHUNK_SIZE,
) -> None:
    """Fit concentration-response curves from a CSV/Parquet file and write AnnData to .h5ad."""
    from upath import UPath

    from drevalpy.curation import curate

    adata = curate(
        _read_table(table),
        replicate_fits=replicate_fits,
        min_concentrations=min_concentrations,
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
    fit_speed: _FitSpeedOption = DEFAULT_FIT_SPEED,
    replicate_fits: _ReplicateFits = False,
    min_concentrations: _MinConcentrations = DEFAULT_MIN_CONCENTRATIONS,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = DEFAULT_MAX_CHUNK_SIZE,
) -> None:
    """Split a curation into chunks of curves, written as `PLAN_DIR/chunks/<name>.parquet`."""
    from upath import UPath

    from drevalpy.curation import plan

    work = plan(
        _read_table(table),
        replicate_fits=replicate_fits,
        min_concentrations=min_concentrations,
        metadata=tuple(metadata or ()),
        normalize=normalize,
        fit_speed=fit_speed,
        max_chunk_size=max_chunk_size,
    )
    directory = UPath(output)
    (directory / "chunks").mkdir(parents=True, exist_ok=True)
    for name, chunk in work.chunks.items():
        _write_parquet(chunk, directory / "chunks" / f"{name}.parquet")
    if work.series is not None:
        _write_parquet(work.series, directory / "series.parquet")


@curation_app.command("fit-chunk")
def fit_chunk_cmd(
    chunk: Annotated[str, typer.Argument(metavar="CHUNK", help="A chunk file written by `drevalpy curation plan`.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output Parquet file with the chunk's fitted curves.")],
) -> None:
    """Fit the curves of one chunk, on one core."""
    from upath import UPath

    from drevalpy.curation import fit_chunk

    _write_parquet(fit_chunk(_read_parquet(UPath(chunk))), UPath(output))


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

    from drevalpy.curation import collect

    work = _load_plan(UPath(plan))
    files = {name: UPath(fitted) / f"{name}.parquet" for name in work.chunks}
    collect(work, {name: _read_parquet(file) for name, file in files.items() if file.exists()}).write_h5ad(
        UPath(output)
    )
