"""``drevalpy predict`` command."""

from __future__ import annotations

from typing import Annotated

import typer
from upath import UPath

from drevalpy.errors import InputNotFoundError

from .final_model import MODEL_FILE


def _saved_model_path(model_dir: UPath) -> UPath:
    """Locate the saved model of a model directory written by ``drevalpy final-model``.

    :param model_dir: The model directory, or a saved model file itself.
    :returns: Path of the saved model archive.
    :raises InputNotFoundError: If *model_dir* does not exist or holds no saved model.
    """
    if not model_dir.exists():
        raise InputNotFoundError(f"Model directory not found: {model_dir}")
    if model_dir.is_file():
        return model_dir
    saved_model = model_dir / MODEL_FILE
    if not saved_model.is_file():
        raise InputNotFoundError(
            f"No {MODEL_FILE} in {model_dir}; is it a directory written by 'drevalpy final-model'?"
        )
    return saved_model


def predict_cmd(
    model: Annotated[
        str, typer.Argument(help="Model directory written by 'drevalpy final-model', or its model.zip file.")
    ],
    dataset: Annotated[str, typer.Argument(help="Dataset name or .h5mu path; every sample-drug pair is predicted.")],
    output: Annotated[str, typer.Option("--output", "-o", help="Output path for the predictions .npz file.")],
) -> None:
    """Predict every sample-drug pair of a dataset with a saved model, measured or not."""
    from drevalpy._predict import predict
    from drevalpy.models import DRPModel

    saved_model = _saved_model_path(UPath(model))
    result = predict(DRPModel.load(saved_model), dataset)

    result.save(output)
    identity = result.identity
    typer.echo(
        f"Predictions: {identity.model_name} on {identity.dataset_name} ({identity.measure}), "
        f"{len(result.predictions)} pairs, {result.n_scored} scored -> {output}"
    )
