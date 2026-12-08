"""Errors raised for mistakes a user can fix, so the CLI can report them without a traceback."""

from __future__ import annotations

__all__ = [
    "DrEvalError",
    "InputNotFoundError",
    "InvalidInputError",
    "NaNPredictionError",
    "NotFittedError",
    "OriginalRunFailedError",
    "OutputDirectoryConflictError",
    "TransductiveScopeError",
    "UnknownNameError",
]


class DrEvalError(Exception):
    """Base class of every error drevalpy raises for a problem in the user's input or setup."""

    def __str__(self) -> str:
        """Return the plain message.

        :returns: The single argument as text; a ``KeyError`` base would otherwise quote it.
        """
        if len(self.args) == 1:
            return str(self.args[0])
        return super().__str__()


class UnknownNameError(DrEvalError, ValueError, KeyError):
    """A name that is not registered, such as a model, dataset, splitter or featurizer."""


class InputNotFoundError(DrEvalError, FileNotFoundError):
    """A file or directory the user pointed at does not exist."""


class InvalidInputError(DrEvalError, ValueError):
    """An argument or input file exists but its value cannot be used."""


class NaNPredictionError(DrEvalError, ValueError):
    """A model predicted NaN for too many test pairs for its scores to describe the test set."""


class NotFittedError(DrEvalError, RuntimeError):
    """A model or predictor was asked to predict or be saved before it was trained or loaded."""


class OutputDirectoryConflictError(DrEvalError, FileExistsError):
    """An output directory holds results that a run with these settings did not write."""


class OriginalRunFailedError(DrEvalError, RuntimeError):
    """The original run of a fold failed, so its stress-test runs have no hyperparameters to reuse."""


class TransductiveScopeError(DrEvalError, ValueError):
    """A transductive model was asked to predict a sample or drug it did not see when it was fitted.

    A transductive model fits on the features of the entities it will predict, so it can only predict those, and
    the entities it trained on.
    """
