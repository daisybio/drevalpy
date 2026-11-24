"""``drevalpy curation`` command group: dose-response curve curation, one command per :mod:`drevalpy.curation` function.

``curate`` reads a well-level dose-response table and writes the AnnData a full curation
produces - see :mod:`drevalpy.curation`. The ``.h5ad`` is the only output: because
:func:`drevalpy.curation.curate` keys ``obs_names``/``var_names`` from the ``sample``/``drug``
columns it was given, a pipeline can curate on native identifiers and remap the indices in a
later, cheap stage.

``plan``, ``fit-chunk`` and ``collect`` run the same curation as separate steps, so a workflow
manager can fit the chunks as parallel jobs on a cluster (:func:`drevalpy.curation.plan`, ``fit_chunk``
and ``collect``).
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

import typer

from drevalpy.curation import DEFAULT_FIT_SPEED, FIT_SPEEDS, FitOptions
from drevalpy.curation._series import DEFAULT_MIN_DOSES
from drevalpy.curation._steps import collect, fit_chunk, plan, read_table
from drevalpy.errors import InvalidInputError

if TYPE_CHECKING:
    import pandas as pd

FitSpeed = StrEnum("FitSpeed", {speed.upper(): speed for speed in FIT_SPEEDS}, module=__name__)
FitSpeed.__doc__ = "Values of ``--fit-speed``, one per level in :data:`drevalpy.curation.FIT_SPEEDS`."
_DEFAULT_FIT_SPEED = FitSpeed(DEFAULT_FIT_SPEED)

curation_app = typer.Typer(
    name="curation",
    help="Fit dose-response curves, in one process or as separate steps.",
    no_args_is_help=True,
)

_Input = Annotated[str, typer.Argument(help="Path to a CSV or Parquet file with well-level dose-response data.")]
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


def _read_frame(input_path: str) -> pd.DataFrame:
    """Read a long-form dose-response table, reporting an unsupported format as a usage error.

    :param input_path: Path to a ``.csv``, ``.parquet`` or ``.pq`` file.
    :returns: The parsed frame.
    :raises typer.BadParameter: If the suffix is not a supported format.
    """
    try:
        return read_table(input_path)
    except InvalidInputError as error:
        raise typer.BadParameter(str(error)) from error


@curation_app.command("curate")
def curate_cmd(
    input_path: _Input,
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5ad file path.")],
    max_workers: Annotated[int, typer.Option("--max-workers", help="Number of worker processes.")] = 4,
    normalize: _Normalize = False,
    fit_speed: _FitSpeedOption = _DEFAULT_FIT_SPEED,
    replicate_fits: _ReplicateFits = False,
    min_doses: _MinDoses = DEFAULT_MIN_DOSES,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = FitOptions.max_chunk_size,
) -> None:
    """Fit dose-response curves from a CSV/Parquet file and write AnnData to .h5ad."""
    from upath import UPath

    from drevalpy.curation import curate

    df = _read_frame(input_path)
    adata = curate(
        df,
        replicate_fits=replicate_fits,
        min_doses=min_doses,
        metadata=tuple(metadata or ()),
        normalize=normalize,
        fit_speed=fit_speed.value,
        max_chunk_size=max_chunk_size,
        max_workers=max_workers,
    )
    adata.write_h5ad(UPath(output))


@curation_app.command("plan")
def plan_cmd(
    input_path: _Input,
    output: Annotated[str, typer.Option("--output", "-o", help="Directory to write the plan and its chunks/ to.")],
    normalize: _Normalize = False,
    fit_speed: _FitSpeedOption = _DEFAULT_FIT_SPEED,
    replicate_fits: _ReplicateFits = False,
    min_doses: _MinDoses = DEFAULT_MIN_DOSES,
    metadata: _Metadata = None,
    max_chunk_size: _MaxChunkSize = FitOptions.max_chunk_size,
) -> None:
    """Split a curation into chunks of curves, written as `PLAN_DIR/chunks/<name>.parquet`."""
    plan(
        input_path,
        output,
        replicate_fits=replicate_fits,
        min_doses=min_doses,
        metadata=tuple(metadata or ()),
        normalize=normalize,
        fit_speed=fit_speed.value,
        max_chunk_size=max_chunk_size,
    )


@curation_app.command("fit-chunk")
def fit_chunk_cmd(
    chunk: Annotated[str, typer.Argument(help="A chunk file written by `drevalpy curation plan`.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output Parquet file with the chunk's fitted curves.")],
) -> None:
    """Fit the curves of one chunk, on one core."""
    fit_chunk(chunk, output)


@curation_app.command("collect")
def collect_cmd(
    plan_dir: Annotated[str, typer.Argument(help="Directory written by `drevalpy curation plan`.")],
    fitted_dir: Annotated[
        str, typer.Argument(help="Directory holding `<chunk name>.parquet` from `fit-chunk` for every chunk.")
    ],
    output: Annotated[str, typer.Option("--output", "-o", help="Output .h5ad file path.")],
) -> None:
    """Assemble the fitted chunks of a plan into the curve AnnData."""
    collect(plan_dir, fitted_dir, output)
