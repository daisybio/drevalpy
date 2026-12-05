"""Central path resolution for drevalpy (cache + config directories)."""

from __future__ import annotations

from platformdirs import user_cache_dir, user_config_dir
from upath import UPath as Path


def get_default_data_dir() -> Path:
    """Return the cache directory for built-in datasets and meta.

    Resolution order:

    1. ``DREVALPY_CACHE_DIR`` environment variable (if set and non-empty).
    2. Platform-specific user cache directory via ``platformdirs``.

    :returns: Resolved cache directory path.
    """
    from drevalpy._utils.settings import Settings

    if cache_dir := Settings().cache_dir:
        return Path(cache_dir)
    return Path(user_cache_dir("drevalpy"))


def get_config_dir() -> Path:
    """Return the config directory for user settings.

    Resolution order:

    1. ``DREVALPY_CONFIG_DIR`` environment variable (if set and non-empty).
    2. Platform-specific user config directory via ``platformdirs``.

    :returns: Resolved config directory path.
    """
    from drevalpy._utils.settings import Settings

    if config_dir := Settings().config_dir:
        return Path(config_dir)
    return Path(user_config_dir("drevalpy"))
