"""The ``DREVALPY_*`` environment variables, read once, typed, in one place.

Every variable is a field of :class:`Settings` (``DREVALPY_FORCE_CPU`` is ``force_cpu``), so
``docs/reference/environment.rst`` documents one class. An empty variable counts as unset, and a
value that does not parse (``DREVALPY_FORCE_CPU=maybe``, invalid JSON in
``DREVALPY_ARTIFACTS_STORAGE_OPTIONS``) raises an error naming the variable.

Callers build ``Settings()`` where they need a value, so a change of the environment, such as a
test's ``monkeypatch.setenv``, is seen at once. ``pydantic_settings`` costs about 0.2 s to import,
so callers import this module inside their functions, never at module scope.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ARTIFACTS_URI = "s3://orakl-open-source-data/drevalpy/artifacts/"


class Settings(BaseSettings):
    """The environment variables DrEvalPy reads, all optional."""

    model_config = SettingsConfigDict(env_prefix="DREVALPY_", env_ignore_empty=True, str_strip_whitespace=True)

    #: Location of downloadable model artifacts; blank means :data:`DEFAULT_ARTIFACTS_URI`.
    artifacts_uri: str | None = None
    #: fsspec options for the artifact location, given as a JSON object.
    artifacts_storage_options: dict[str, Any] = {}
    #: Where downloaded datasets and artifacts are cached; blank means the platform's cache directory.
    cache_dir: str | None = None
    #: Where user-registered datasets are stored; blank means the platform's config directory.
    config_dir: str | None = None
    #: Extension directories loaded without ``-e``, joined with :data:`os.pathsep`.
    extensions_dir: str = ""
    #: Keep the built-in torch components on the CPU.
    force_cpu: bool = False
    #: Seconds between the GPU utilization log lines of ``run``, ``final-model`` and ``experiment``; 0 turns them off.
    gpu_log_interval: float = 60.0
    #: Largest share of NaN or infinite test predictions a run may have and still be scored, from 0 to 1; unset
    #: means ``drevalpy.execution._fit.MAX_NAN_PREDICTION_SHARE`` (0.2).
    max_nan_prediction_share: float | None = Field(default=None, ge=0.0, le=1.0)
    #: Re-raise the error of a plugin that fails to import.
    strict_plugins: bool = False
