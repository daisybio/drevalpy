"""Rich logging output for drevalpy applications.

Every module logs through ``logging.getLogger(__name__)``, so its records propagate to the ``drevalpy``
logger. Importing the package only attaches a :class:`logging.NullHandler` to that logger, as is
conventional for libraries; applications call :func:`setup_logging` to get Rich output.
"""

import logging

from rich.logging import RichHandler

_FORMAT = "%(message)s"
_LOG_LEVEL = logging.INFO


def setup_logging(level: int = _LOG_LEVEL) -> None:
    """Configure the drevalpy logger with Rich output.

    Call this once at application startup. Subsequent calls update the level and do not add a
    second Rich handler.

    :param level: Logging level (default: INFO).
    """
    logger = logging.getLogger("drevalpy")
    if not any(isinstance(h, RichHandler) for h in logger.handlers):
        handler = RichHandler(
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level)

