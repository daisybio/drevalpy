"""Module containing the drevalpy suite.

The entry points that train models are named after what they return: :func:`experiment` returns an
experiment, :func:`run` a run (one model trained and evaluated on one fold) and :func:`final_model` a
final model, trained on every usable pair of a dataset for use on new data.

Each task has one name, the same in Python and on the command line: every top-level function is also a
``drevalpy <name>`` command (``_`` is ``-``), and a command group is a subpackage, so ``drevalpy curation plan``
is ``drevalpy.curation.plan``. A function takes loaded objects, and a dataset also by registered name or ``.h5mu``
path; the command reads its file arguments, calls the function with the same parameters and writes what it returns
to ``--output``. The one directory a function writes itself is the ``output_dir`` of :func:`experiment`, its resume
store, which the command's ``--output`` names. ``tests/cli/test_surface.py`` checks the names.
"""

import logging
from importlib.metadata import version

from . import registry as registry
from ._aggregate import aggregate as aggregate
from ._describe import describe as describe
from ._experiment import experiment as experiment
from ._final_model import final_model as final_model
from ._predict import predict as predict
from ._run import run as run
from .data import concat as concat
from .data import split as split
from .data import synthetic as synthetic
from .data.datasets import load as load
from .execution import randomization as randomization
from .execution import robustness as robustness
from .models import DRPModel as DRPModel
from .models import ModelSpec as ModelSpec
from .models.tuning import Tuning as Tuning
from .visualization.report import report as report

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = version("drevalpy")
