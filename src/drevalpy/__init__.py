"""Module containing the drevalpy suite.

The entry points that train models are named after what they return: :func:`experiment` returns an
experiment, :func:`run` a run (one model trained and evaluated on one fold) and :func:`final_model` a
final model, trained on every usable pair of a dataset for use on new data.
"""

from importlib.metadata import version

from . import registry as registry
from ._experiment import experiment as experiment
from ._final_model import final_model as final_model
from ._run import run as run
from .data import split as split
from .data import synthetic as synthetic
from .data.datasets import load as load
from .execution import randomization as randomization
from .execution import robustness as robustness
from .models import DRPModel as DRPModel
from .models import ModelSpec as ModelSpec
from .models.tuning import Tuning as Tuning

__version__ = version("drevalpy")
